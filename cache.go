// Package cacheaside implements a small in-process read-through cache with
// version-aware invalidation and safe, single-flight backfills.
//
// The cache is designed for the usual "write the database, then invalidate the
// cache" pattern.  Database rows carry monotonically increasing versions, and
// both an update and a delete produce a new version.  A missing row is cached
// too, as a negative entry with its own (shorter) lifetime.
package cacheaside

import (
	"context"
	"errors"
	"sync"
	"time"
)

// ErrLoaderPanic is returned to every caller that shares a load whose loader
// panicked.  The cache remains usable afterwards.
var ErrLoaderPanic = errors.New("cacheaside: loader panicked")

// Entry is the value returned by a Loader.  Exists distinguishes a missing
// database row from a present row with a zero value.  Version is the row
// version the loader observed; every database modification, including a
// deletion, produces a new, larger version.
type Entry struct {
	Value   any
	Version uint64
	Exists  bool
}

// Loader reads a key from the source of truth.  It is called with a context
// that is detached from any one caller's cancellation (see Cache.Get).
type Loader func(ctx context.Context, key string) (Entry, error)

// Clock is the cache's source of time.  Tests can substitute a fake clock.
type Clock interface {
	Now() time.Time
}

// ClockFunc adapts an ordinary function to Clock.
type ClockFunc func() time.Time

// Now implements Clock.
func (f ClockFunc) Now() time.Time { return f() }

// Config holds the three lifetimes used by the cache.
type Config struct {
	// EntryTTL is how long a positive entry is considered fresh.
	EntryTTL time.Duration
	// NegativeTTL is how long an entry for a missing row is considered fresh.
	NegativeTTL time.Duration
	// InvalidationRetention is how long an invalidation record continues to
	// impose a minimum version on new writes.
	InvalidationRetention time.Duration
}

// Stats is a snapshot of the cache counters.
type Stats struct {
	// Hits counts Get calls served from the cache.
	Hits uint64
	// Misses counts Get calls not served from the cache.  Every caller that
	// shares an in-flight load is counted, as is the caller that initiates it.
	Misses uint64
	// Loads counts actual Loader invocations.
	Loads uint64
	// RejectedBackfills counts load results that were returned to callers but
	// were not put into the cache.  It is counted per load, not per waiter.
	RejectedBackfills uint64
}

// Cache is an in-process, concurrency-safe cache.
type Cache struct {
	loader Loader
	clock  Clock
	cfg    Config

	mu sync.Mutex

	entries     map[string]cachedEntry
	records     map[string]invalidationRecord
	generations map[string]uint64
	// flights holds the newest load for a key.  It is joinable only while its
	// start generation still equals generations[key].
	flights map[string]*flight
	// active keeps every unfinished load, including loads that a newer
	// invalidation has made unjoinable, so invalidations can raise their
	// required version.
	active map[string]map[*flight]struct{}

	stats Stats
}

type cachedEntry struct {
	entry    Entry
	storedAt time.Time
}

type invalidationRecord struct {
	version uint64
	expires time.Time
}

// flight is one shared Loader invocation.
type flight struct {
	key      string
	startGen uint64
	// minVersion is the largest invalidation version seen after this load
	// started.  It is retained for as long as the load is in flight, even
	// after the corresponding invalidation record has expired.
	minVersion uint64

	done     chan struct{}
	entry    Entry
	err      error
	panicked bool
}

// New constructs a Cache.  The same loader, clock and durations are used for
// the life of the cache.
func New(loader Loader, clock Clock, cfg Config) *Cache {
	if loader == nil {
		panic("cacheaside: nil Loader")
	}
	if clock == nil {
		panic("cacheaside: nil Clock")
	}
	return &Cache{
		loader:      loader,
		clock:       clock,
		cfg:         cfg,
		entries:     make(map[string]cachedEntry),
		records:     make(map[string]invalidationRecord),
		generations: make(map[string]uint64),
		flights:     make(map[string]*flight),
		active:      make(map[string]map[*flight]struct{}),
	}
}

// Get returns the current value for key.  An entry is a hit only while its age
// is strictly less than its lifetime; at exactly the lifetime it is expired.
//
// On a miss, concurrent callers for the same key and generation share one
// load.  A caller whose context is canceled returns that cancellation to it
// alone; the load and the backfill continue for the other callers.
func (c *Cache) Get(ctx context.Context, key string) (Entry, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	now := c.clock.Now()

	c.mu.Lock()
	if cached, ok := c.entries[key]; ok {
		ttl := c.cfg.EntryTTL
		if !cached.entry.Exists {
			ttl = c.cfg.NegativeTTL
		}
		if now.Sub(cached.storedAt) < ttl {
			c.stats.Hits++
			c.mu.Unlock()
			return cached.entry, nil
		}
	}

	c.stats.Misses++
	gen := c.generations[key]

	f := c.flights[key]
	if f == nil || f.startGen != gen {
		// No load, or only loads started before the most recent invalidation.
		// Such old loads may still be running; this Get starts a new one.
		f = &flight{
			key:      key,
			startGen: gen,
			done:     make(chan struct{}),
		}
		c.flights[key] = f
		if c.active[key] == nil {
			c.active[key] = make(map[*flight]struct{})
		}
		c.active[key][f] = struct{}{}
		c.stats.Loads++

		// The loader must outlive one caller's canceled context.
		loadCtx := context.WithoutCancel(ctx)
		go c.runLoad(loadCtx, f)
	}
	c.mu.Unlock()

	// Wait for the shared result, or for this caller's own cancellation.
	// Checking ctx.Err after a completed load means a caller canceled before
	// completion observes its cancellation rather than a race with done.
	select {
	case <-f.done:
		if err := ctx.Err(); err != nil {
			return Entry{}, err
		}
	case <-ctx.Done():
		return Entry{}, ctx.Err()
	}

	if f.panicked {
		return Entry{}, ErrLoaderPanic
	}
	return f.entry, f.err
}

// Invalidate records that the row for key is now at least at version.
// Cached entries older than version are dropped.  Entries at or above it are
// kept.  Until the invalidation record expires, backfills must also be at
// least at the largest recorded version.
func (c *Cache) Invalidate(key string, version uint64) {
	now := c.clock.Now()

	c.mu.Lock()
	defer c.mu.Unlock()

	c.generations[key]++

	if cached, ok := c.entries[key]; ok && cached.entry.Version < version {
		delete(c.entries, key)
	}

	rec, ok := c.records[key]
	if ok && now.Before(rec.expires) {
		if version > rec.version {
			rec.version = version
		}
	} else {
		rec = invalidationRecord{version: version}
	}
	rec.expires = now.Add(c.cfg.InvalidationRetention)
	c.records[key] = rec

	// Every active load started before this invalidation.  Remember the
	// version floor on the flight itself: this is what keeps a late stale
	// backfill from being accepted after the record has expired.
	for f := range c.active[key] {
		if f.startGen < c.generations[key] && version > f.minVersion {
			f.minVersion = version
		}
	}
}

// Stats returns a consistent snapshot of the counters.
func (c *Cache) Stats() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.stats
}

func (c *Cache) runLoad(ctx context.Context, f *flight) {
	var (
		entry  Entry
		err    error
		caught any
	)

	func() {
		defer func() { caught = recover() }()
		entry, err = c.loader(ctx, f.key)
	}()

	now := c.clock.Now()

	c.mu.Lock()
	switch {
	case caught != nil:
		f.panicked = true
	case err != nil:
		// Errors are never cached; the next Get starts a fresh load.
		f.err = err
	default:
		f.entry = entry
		if c.canStoreLocked(f, entry, now) {
			c.entries[f.key] = cachedEntry{entry: entry, storedAt: now}
		} else {
			c.stats.RejectedBackfills++
		}
	}

	// Remove this load as the joinable one only if no newer load replaced it.
	if c.flights[f.key] == f {
		delete(c.flights, f.key)
	}
	if seen := c.active[f.key]; seen != nil {
		delete(seen, f)
		if len(seen) == 0 {
			delete(c.active, f.key)
		}
	}
	c.mu.Unlock()

	close(f.done)
}

// canStoreLocked applies the write conditions for a successful load.  The
// caller holds c.mu.
func (c *Cache) canStoreLocked(f *flight, entry Entry, now time.Time) bool {
	required := f.minVersion
	if rec, ok := c.records[f.key]; ok && now.Before(rec.expires) {
		if rec.version > required {
			required = rec.version
		}
	}
	if entry.Version < required {
		return false
	}

	// A later load may already have installed a newer version.
	if cached, ok := c.entries[f.key]; ok && cached.entry.Version > entry.Version {
		return false
	}
	return true
}
