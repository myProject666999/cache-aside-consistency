package cacheaside

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func testConfig() Config {
	return Config{
		EntryTTL:              60 * time.Second,
		NegativeTTL:           3 * time.Second,
		InvalidationRetention: 10 * time.Second,
	}
}

// fakeClock is advanced explicitly by tests.
type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock() *fakeClock {
	return &fakeClock{now: time.Unix(1000, 0)}
}

func (f *fakeClock) Now() time.Time {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.now
}

func (f *fakeClock) Advance(d time.Duration) {
	f.mu.Lock()
	f.now = f.now.Add(d)
	f.mu.Unlock()
}

// pendingLoad is one Loader invocation that the test releases explicitly.
type pendingLoad struct {
	key     string
	ctx     context.Context
	release chan struct{}
	entry   Entry
	err     error
	doPanic bool
}

func (p *pendingLoad) releaseWith(e Entry) {
	p.entry = e
	close(p.release)
}

func (p *pendingLoad) releaseErr(err error) {
	p.err = err
	close(p.release)
}

func (p *pendingLoad) releasePanic() {
	p.doPanic = true
	close(p.release)
}

// harness wires a fake clock and a release-controlled loader into a Cache.
type harness struct {
	t       *testing.T
	clock   *fakeClock
	cache   *Cache
	started chan *pendingLoad
}

func newHarness(t *testing.T) *harness {
	t.Helper()
	h := &harness{
		t:       t,
		clock:   newFakeClock(),
		started: make(chan *pendingLoad, 1024),
	}
	h.cache = New(h.load, h.clock, testConfig())
	return h
}

func (h *harness) load(ctx context.Context, key string) (Entry, error) {
	p := &pendingLoad{key: key, ctx: ctx, release: make(chan struct{})}
	h.started <- p
	<-p.release
	if p.doPanic {
		panic("loader panic")
	}
	return p.entry, p.err
}

// waitLoad waits for the next Loader call and returns its release handle.
func (h *harness) waitLoad() *pendingLoad {
	h.t.Helper()
	select {
	case p := <-h.started:
		return p
	case <-time.After(10 * time.Second):
		h.t.Fatal("timed out waiting for loader call")
		return nil
	}
}

// wantNoLoad asserts that no loader call starts within d.
func (h *harness) wantNoLoad(d time.Duration) {
	h.t.Helper()
	select {
	case p := <-h.started:
		close(p.release)
		h.t.Fatalf("unexpected loader call for key %q", p.key)
	case <-time.After(d):
	}
}

type getResult struct {
	entry Entry
	err   error
}

func asyncGet(c *Cache, ctx context.Context, key string) <-chan getResult {
	ch := make(chan getResult, 1)
	go func() {
		e, err := c.Get(ctx, key)
		ch <- getResult{entry: e, err: err}
	}()
	return ch
}

func await(t *testing.T, ch <-chan getResult) getResult {
	t.Helper()
	select {
	case r := <-ch:
		return r
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for Get")
		return getResult{}
	}
}

// waitFor polls a condition; used to wait until all callers have entered Get.
func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for: %s", what)
		}
		time.Sleep(100 * time.Microsecond)
	}
}

func wantStats(t *testing.T, got, want Stats) {
	t.Helper()
	if got != want {
		t.Fatalf("stats = %+v, want %+v", got, want)
	}
}

func checkValue(t *testing.T, e Entry, value any, version uint64, exists bool) {
	t.Helper()
	if e.Value != value || e.Version != version || e.Exists != exists {
		t.Fatalf("entry = %+v, want value=%v version=%d exists=%v", e, value, version, exists)
	}
}

// 改价与回填交错：晚到的旧版本不能覆盖已提交的新版本。
func TestPriceChangeBackfillInterleaving(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	aCh := asyncGet(c, context.Background(), "item-1001")
	aLoad := h.waitLoad()
	if loads := c.Stats().Loads; loads != 1 {
		t.Fatalf("loads = %d, want 1", loads)
	}

	// 改价事务提交后业务主动失效。
	c.Invalidate("item-1001", 6)

	bCh := asyncGet(c, context.Background(), "item-1001")
	bLoad := h.waitLoad()
	bLoad.releaseWith(Entry{Value: 9900, Version: 6, Exists: true})
	if r := await(t, bCh); r.err != nil {
		t.Fatalf("B: %v", r.err)
	} else {
		checkValue(t, r.entry, 9900, 6, true)
	}

	// 慢加载此刻才返回旧值。
	aLoad.releaseWith(Entry{Value: 12000, Version: 5, Exists: true})
	if r := await(t, aCh); r.err != nil {
		t.Fatalf("A: %v", r.err)
	} else {
		checkValue(t, r.entry, 12000, 5, true) // A 自己拿到旧值
	}

	// C 命中，说明缓存里仍是新值。
	got, err := c.Get(context.Background(), "item-1001")
	if err != nil {
		t.Fatalf("C: %v", err)
	}
	checkValue(t, got, 9900, 6, true)

	wantStats(t, c.Stats(), Stats{Hits: 1, Misses: 2, Loads: 2, RejectedBackfills: 1})
}

// 慢加载越过失效记录保留期：记录过期后晚到的旧加载仍必须被拒绝。
func TestSlowLoadAcrossRetention(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	ch := asyncGet(c, context.Background(), "item-7")
	load := h.waitLoad()

	c.Invalidate("item-7", 7) // 第 0 秒，记录保留到第 10 秒

	h.clock.Advance(30 * time.Second)
	load.releaseWith(Entry{Value: "v6", Version: 6, Exists: true})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("甲: %v", r.err)
	} else {
		checkValue(t, r.entry, "v6", 6, true)
	}

	if rejected := c.Stats().RejectedBackfills; rejected != 1 {
		t.Fatalf("rejected = %d, want 1 (第 30 秒记录已过期，但旧加载仍被拒)", rejected)
	}

	h.clock.Advance(time.Second) // 第 31 秒

	ch2 := asyncGet(c, context.Background(), "item-7")
	load2 := h.waitLoad()
	load2.releaseWith(Entry{Value: "v7", Version: 7, Exists: true})
	if r := await(t, ch2); r.err != nil {
		t.Fatalf("第二次加载: %v", r.err)
	} else {
		checkValue(t, r.entry, "v7", 7, true)
	}

	got, err := c.Get(context.Background(), "item-7")
	if err != nil {
		t.Fatalf("命中: %v", err)
	}
	checkValue(t, got, "v7", 7, true)

	wantStats(t, c.Stats(), Stats{Hits: 1, Misses: 2, Loads: 2, RejectedBackfills: 1})
}

// 热点键：同时未命中共用一次加载，错误共用，下次 Get 重新加载。
func TestHotKeySingleFlight(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	const callers = 50
	boom := errors.New("boom")

	start := make(chan struct{})
	results := make([]getResult, callers)
	var wg sync.WaitGroup
	wg.Add(callers)
	for i := 0; i < callers; i++ {
		go func(i int) {
			defer wg.Done()
			<-start
			results[i].entry, results[i].err = c.Get(context.Background(), "hot")
		}(i)
	}
	close(start)

	load := h.waitLoad()
	waitFor(t, "50 callers to join one load", func() bool {
		s := c.Stats()
		return s.Misses == callers && s.Loads == 1
	})
	h.wantNoLoad(100 * time.Millisecond)

	load.releaseErr(boom)
	wg.Wait()

	for i, r := range results {
		if !errors.Is(r.err, boom) {
			t.Fatalf("caller %d got err %v, want shared boom", i, r.err)
		}
	}

	// 错误不进缓存，下一次 Get 重新加载。
	ch := asyncGet(c, context.Background(), "hot")
	load2 := h.waitLoad()
	load2.releaseWith(Entry{Value: "ok", Version: 1, Exists: true})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("reload: %v", r.err)
	} else {
		checkValue(t, r.entry, "ok", 1, true)
	}

	got, err := c.Get(context.Background(), "hot")
	if err != nil {
		t.Fatalf("hit: %v", err)
	}
	checkValue(t, got, "ok", 1, true)

	wantStats(t, c.Stats(), Stats{Hits: 1, Misses: 51, Loads: 2})
}

// 不存在条目有自己的存活期，且在恰好等于存活期时过期。
func TestNegativeEntryTTL(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	ch := asyncGet(c, context.Background(), "neg")
	load := h.waitLoad()
	load.releaseWith(Entry{Version: 7, Exists: false})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("seed: %v", r.err)
	} else {
		checkValue(t, r.entry, nil, 7, false)
	}

	h.clock.Advance(2 * time.Second) // 第 2 秒
	got, err := c.Get(context.Background(), "neg")
	if err != nil {
		t.Fatalf("hit at 2s: %v", err)
	}
	checkValue(t, got, nil, 7, false)

	h.clock.Advance(time.Second) // 第 3 秒，年龄恰好等于 NegativeTTL
	ch2 := asyncGet(c, context.Background(), "neg")
	load2 := h.waitLoad() // 过期即重新加载
	load2.releaseWith(Entry{Version: 8, Exists: false})
	if r := await(t, ch2); r.err != nil {
		t.Fatalf("reload: %v", r.err)
	} else {
		checkValue(t, r.entry, nil, 8, false)
	}

	wantStats(t, c.Stats(), Stats{Hits: 1, Misses: 2, Loads: 2})
}

// 对不存在条目执行失效：低版本不删，相等不删，更高版本才删。
func TestInvalidateNegativeEntry(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	ch := asyncGet(c, context.Background(), "neg")
	load := h.waitLoad()
	load.releaseWith(Entry{Version: 7, Exists: false})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("seed: %v", r.err)
	}

	h.clock.Advance(time.Second) // 第 1 秒，仍在 3 秒负条目存活期内

	c.Invalidate("neg", 6) // 低于条目版本：不改变
	got, err := c.Get(context.Background(), "neg")
	if err != nil {
		t.Fatalf("after invalidate 6: %v", err)
	}
	checkValue(t, got, nil, 7, false)

	c.Invalidate("neg", 7) // 等于条目版本：保留
	got, err = c.Get(context.Background(), "neg")
	if err != nil {
		t.Fatalf("after invalidate 7: %v", err)
	}
	checkValue(t, got, nil, 7, false)

	c.Invalidate("neg", 8) // 高于条目版本：删除
	ch2 := asyncGet(c, context.Background(), "neg")
	load2 := h.waitLoad()
	load2.releaseWith(Entry{Version: 8, Exists: false})
	if r := await(t, ch2); r.err != nil {
		t.Fatalf("after invalidate 8: %v", r.err)
	} else {
		checkValue(t, r.entry, nil, 8, false)
	}

	wantStats(t, c.Stats(), Stats{Hits: 2, Misses: 2, Loads: 2})
}

// 失效先于回填：保留期内返回的低版本不回填，但调用方拿到它。
func TestInvalidateBeforeBackfill(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	c.Invalidate("late", 7) // 缓存为空时先收到失效

	ch := asyncGet(c, context.Background(), "late")
	load := h.waitLoad()
	h.clock.Advance(time.Second) // 第 1 秒，仍在保留期内
	load.releaseWith(Entry{Value: "v6", Version: 6, Exists: true})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("stale load: %v", r.err)
	} else {
		checkValue(t, r.entry, "v6", 6, true) // 调用方仍拿到结果
	}
	if got := c.Stats().RejectedBackfills; got != 1 {
		t.Fatalf("rejected = %d, want 1", got)
	}

	ch2 := asyncGet(c, context.Background(), "late")
	load2 := h.waitLoad()
	load2.releaseWith(Entry{Value: "v7", Version: 7, Exists: true})
	if r := await(t, ch2); r.err != nil {
		t.Fatalf("fresh load: %v", r.err)
	} else {
		checkValue(t, r.entry, "v7", 7, true)
	}

	// 存入于第 1 秒，之后命中直到 60 秒存活期结束。
	got, err := c.Get(context.Background(), "late")
	if err != nil {
		t.Fatalf("hit: %v", err)
	}
	checkValue(t, got, "v7", 7, true)

	h.clock.Advance(59*time.Second + 900*time.Millisecond) // 60.9s，年龄 59.9
	got, err = c.Get(context.Background(), "late")
	if err != nil {
		t.Fatalf("hit at 59.9s: %v", err)
	}
	checkValue(t, got, "v7", 7, true)

	h.clock.Advance(100 * time.Millisecond) // 61.0s，年龄恰好 60s
	ch3 := asyncGet(c, context.Background(), "late")
	load3 := h.waitLoad()
	load3.releaseWith(Entry{Value: "v7", Version: 7, Exists: true})
	if r := await(t, ch3); r.err != nil {
		t.Fatalf("expired at 60s: %v", r.err)
	}

	wantStats(t, c.Stats(), Stats{Hits: 2, Misses: 3, Loads: 3, RejectedBackfills: 1})
}

// 存活期边界：等于存活期即过期；同版本回填覆盖并刷新存活时间。
func TestEntryTTLAndRefresh(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	ch := asyncGet(c, context.Background(), "ttl")
	load := h.waitLoad()
	load.releaseWith(Entry{Value: "v3", Version: 3, Exists: true})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("seed: %v", r.err)
	}

	h.clock.Advance(59*time.Second + 900*time.Millisecond) // 59.9s
	got, err := c.Get(context.Background(), "ttl")
	if err != nil {
		t.Fatalf("hit at 59.9s: %v", err)
	}
	checkValue(t, got, "v3", 3, true)

	h.clock.Advance(100 * time.Millisecond) // 60s，恰好过期
	ch2 := asyncGet(c, context.Background(), "ttl")
	load2 := h.waitLoad()
	load2.releaseWith(Entry{Value: "v3", Version: 3, Exists: true}) // 同版本
	if r := await(t, ch2); r.err != nil {
		t.Fatalf("reload: %v", r.err)
	}

	// 若同版本回填没有刷新存活时间，这一刻应已过期。
	h.clock.Advance(59*time.Second + 900*time.Millisecond) // 119.9s
	got, err = c.Get(context.Background(), "ttl")
	if err != nil {
		t.Fatalf("hit at 119.9s: %v", err)
	}
	checkValue(t, got, "v3", 3, true)

	h.clock.Advance(100 * time.Millisecond) // 120s，恰好又过期
	ch3 := asyncGet(c, context.Background(), "ttl")
	load3 := h.waitLoad()
	load3.releaseWith(Entry{Value: "v3", Version: 3, Exists: true})
	if r := await(t, ch3); r.err != nil {
		t.Fatalf("expired at 120s: %v", r.err)
	}

	wantStats(t, c.Stats(), Stats{Hits: 2, Misses: 3, Loads: 3})
}

// 失效记录保留最大版本，且后到的低版本加载被拒绝。
func TestInvalidationRetainsMaxVersion(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	ch := asyncGet(c, context.Background(), "rec")
	load := h.waitLoad()
	load.releaseWith(Entry{Value: "v3", Version: 3, Exists: true})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("seed: %v", r.err)
	}

	h.clock.Advance(10 * time.Second) // 第 10 秒
	c.Invalidate("rec", 5)
	c.Invalidate("rec", 4) // 后到的低版本

	h.clock.Advance(2 * time.Second) // 第 12 秒

	ch2 := asyncGet(c, context.Background(), "rec")
	load2 := h.waitLoad()
	load2.releaseWith(Entry{Value: "v4", Version: 4, Exists: true})
	if r := await(t, ch2); r.err != nil {
		t.Fatalf("v4 load: %v", r.err)
	} else {
		checkValue(t, r.entry, "v4", 4, true) // 调用方拿到，但不入缓存
	}
	if got := c.Stats().RejectedBackfills; got != 1 {
		t.Fatalf("rejected = %d, want 1", got)
	}

	ch3 := asyncGet(c, context.Background(), "rec")
	load3 := h.waitLoad()
	load3.releaseWith(Entry{Value: "v5", Version: 5, Exists: true})
	if r := await(t, ch3); r.err != nil {
		t.Fatalf("v5 load: %v", r.err)
	}
	got, err := c.Get(context.Background(), "rec")
	if err != nil {
		t.Fatalf("hit: %v", err)
	}
	checkValue(t, got, "v5", 5, true)

	wantStats(t, c.Stats(), Stats{Hits: 1, Misses: 3, Loads: 3, RejectedBackfills: 1})
}

// 删除行的失效会移走缓存中的旧条目。
func TestInvalidateRemovesCachedEntry(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	ch := asyncGet(c, context.Background(), "row")
	load := h.waitLoad()
	load.releaseWith(Entry{Value: "v8", Version: 8, Exists: true})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("seed: %v", r.err)
	}

	h.clock.Advance(time.Second)
	c.Invalidate("row", 9) // 删除行，版本 9

	ch2 := asyncGet(c, context.Background(), "row")
	load2 := h.waitLoad() // 旧条目已被删除，必须重新加载
	load2.releaseWith(Entry{Version: 9, Exists: false})
	if r := await(t, ch2); r.err != nil {
		t.Fatalf("reload: %v", r.err)
	} else {
		checkValue(t, r.entry, nil, 9, false)
	}

	got, err := c.Get(context.Background(), "row")
	if err != nil {
		t.Fatalf("hit 1: %v", err)
	}
	checkValue(t, got, nil, 9, false)

	h.clock.Advance(2 * time.Second)
	got, err = c.Get(context.Background(), "row")
	if err != nil {
		t.Fatalf("hit 2: %v", err)
	}
	checkValue(t, got, nil, 9, false)

	h.clock.Advance(time.Second) // 恰好 3 秒，负条目过期
	ch3 := asyncGet(c, context.Background(), "row")
	load3 := h.waitLoad()
	load3.releaseWith(Entry{Version: 9, Exists: false})
	if r := await(t, ch3); r.err != nil {
		t.Fatalf("expired: %v", r.err)
	}

	wantStats(t, c.Stats(), Stats{Hits: 2, Misses: 3, Loads: 3})
}

// 删除前开始的加载不能把已删除的行写回。
func TestStaleBackfillAfterDeleteRejected(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	ch := asyncGet(c, context.Background(), "row")
	seed := h.waitLoad()
	seed.releaseWith(Entry{Value: "v8", Version: 8, Exists: true})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("seed: %v", r.err)
	}

	h.clock.Advance(60 * time.Second) // 让条目过期，使下一次 Get 去加载

	staleCh := asyncGet(c, context.Background(), "row")
	staleLoad := h.waitLoad() // 开始于删除之前

	c.Invalidate("row", 9) // 行在版本 9 被删除

	staleLoad.releaseWith(Entry{Value: "v8", Version: 8, Exists: true})
	if r := await(t, staleCh); r.err != nil {
		t.Fatalf("stale: %v", r.err)
	} else {
		checkValue(t, r.entry, "v8", 8, true) // 调用方拿到旧值
	}
	if got := c.Stats().RejectedBackfills; got != 1 {
		t.Fatalf("rejected = %d, want 1", got)
	}

	ch2 := asyncGet(c, context.Background(), "row")
	load2 := h.waitLoad()
	load2.releaseWith(Entry{Version: 9, Exists: false})
	if r := await(t, ch2); r.err != nil {
		t.Fatalf("fresh: %v", r.err)
	} else {
		checkValue(t, r.entry, nil, 9, false)
	}

	for i := 0; i < 2; i++ {
		h.clock.Advance(time.Second)
		got, err := c.Get(context.Background(), "row")
		if err != nil {
			t.Fatalf("negative hit %d: %v", i, err)
		}
		checkValue(t, got, nil, 9, false)
	}

	wantStats(t, c.Stats(), Stats{Hits: 2, Misses: 3, Loads: 3, RejectedBackfills: 1})
}

// 调用方取消只影响自己，加载继续，结果照常入缓存。
func TestCanceledCallerDoesNotAbortLoad(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	ctxA, cancelA := context.WithCancel(context.Background())
	aCh := asyncGet(c, ctxA, "share")
	load := h.waitLoad()

	bCh := asyncGet(c, context.Background(), "share")
	waitFor(t, "B to join A's load", func() bool {
		s := c.Stats()
		return s.Misses == 2 && s.Loads == 1
	})

	cancelA()
	if r := await(t, aCh); !errors.Is(r.err, context.Canceled) {
		t.Fatalf("A err = %v, want context.Canceled", r.err)
	}
	if err := load.ctx.Err(); err != nil {
		t.Fatalf("loader context was canceled: %v", err) // 加载不应被取消
	}

	load.releaseWith(Entry{Value: "shared", Version: 4, Exists: true})
	if r := await(t, bCh); r.err != nil {
		t.Fatalf("B: %v", r.err)
	} else {
		checkValue(t, r.entry, "shared", 4, true)
	}

	got, err := c.Get(context.Background(), "share")
	if err != nil {
		t.Fatalf("hit: %v", err)
	}
	checkValue(t, got, "shared", 4, true)

	wantStats(t, c.Stats(), Stats{Hits: 1, Misses: 2, Loads: 1})
}

// panic 传播给所有共用者，缓存继续可用。
func TestLoaderPanicShared(t *testing.T) {
	h := newHarness(t)
	c := h.cache

	aCh := asyncGet(c, context.Background(), "p")
	p := h.waitLoad()
	bCh := asyncGet(c, context.Background(), "p")
	waitFor(t, "both callers to join", func() bool {
		s := c.Stats()
		return s.Misses == 2 && s.Loads == 1
	})

	p.releasePanic()
	for name, ch := range map[string]<-chan getResult{"A": aCh, "B": bCh} {
		if r := await(t, ch); !errors.Is(r.err, ErrLoaderPanic) {
			t.Fatalf("%s err = %v, want ErrLoaderPanic", name, r.err)
		}
	}

	// 缓存仍可用。
	ch := asyncGet(c, context.Background(), "p")
	load := h.waitLoad()
	load.releaseWith(Entry{Value: "ok", Version: 1, Exists: true})
	if r := await(t, ch); r.err != nil {
		t.Fatalf("after panic: %v", r.err)
	} else {
		checkValue(t, r.entry, "ok", 1, true)
	}

	got, err := c.Get(context.Background(), "p")
	if err != nil {
		t.Fatalf("hit: %v", err)
	}
	checkValue(t, got, "ok", 1, true)

	wantStats(t, c.Stats(), Stats{Hits: 1, Misses: 3, Loads: 2})
}

// 并发交错的压力测试：配合 -race 验证无数据竞争，并检查最终不变量。
func TestConcurrentInterleavings(t *testing.T) {
	var version atomic.Uint64
	clock := newFakeClock()
	c := New(func(ctx context.Context, key string) (Entry, error) {
		v := version.Add(1)
		return Entry{Value: v, Version: v, Exists: true}, nil
	}, clock, testConfig())

	keys := []string{"a", "b", "c"}
	var gets atomic.Uint64
	var wg sync.WaitGroup

	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 300; i++ {
				c.Get(context.Background(), keys[(g+i)%len(keys)])
				gets.Add(1)
			}
		}(g)
	}

	lastInvalidate := map[string]uint64{}
	var invMu sync.Mutex
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 120; i++ {
			v := version.Add(1)
			key := keys[i%len(keys)]
			c.Invalidate(key, v)
			invMu.Lock()
			if v > lastInvalidate[key] {
				lastInvalidate[key] = v
			}
			invMu.Unlock()
			if i%10 == 0 {
				clock.Advance(100 * time.Millisecond)
			}
		}
	}()

	wg.Wait()

	st := c.Stats()
	if st.Hits+st.Misses != gets.Load() {
		t.Fatalf("hits(%d)+misses(%d) != gets(%d)", st.Hits, st.Misses, gets.Load())
	}

	// 缓存中留下的条目版本不得低于该键最后一次失效的版本。
	c.mu.Lock()
	defer c.mu.Unlock()
	for key, ce := range c.entries {
		invMu.Lock()
		last := lastInvalidate[key]
		invMu.Unlock()
		if ce.entry.Version < last {
			t.Fatalf("key %q cached version %d < last invalidation %d", key, ce.entry.Version, last)
		}
	}
}
