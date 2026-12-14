//! Shared KV pool (`--kv-pool lazy|full`) for the Qwen4 serving path (SealKV
//! and the row-major KV formats, k8v4 first).
//!
//! The pool itself lives in the state (`BatchGpuState::kv_pool`, geometry in
//! `gpu::kv_pool_geom`); this module is the scheduler semantics, mirroring the EXL3
//! server (`exl3_serve::{admission,step,prefill}`) and the Inkling-2 port:
//!
//! - Admission maps the prompt's whole extent up front, evicting idle lanes
//!   (smallest first, largest idle kept) while the pool is full. A prompt that still
//!   cannot fit while other lanes decode WAITS at the head of the queue
//!   (`kv_pool_admit_gate` in the run loop); a prompt that can never fit the pool
//!   finishes `length` at admission instead of waiting forever.
//! - Every decode round maps each lane ahead of its speculative block
//!   (`kv_pool_decode_sweep`, the one place all decode arms pass). A lane the pool
//!   cannot grow ends with finish=length; the other lanes still decode, and the
//!   ended lane's pages become evictable for the survivors in the same sweep.
//! - Eviction archives the victim's cached prefix into the PrefixPool first
//!   (snapshot before drop), then invalidates its slot bookkeeping, then hands the
//!   pages back. A later turn of that conversation restores from the PrefixPool
//!   (destination extent ensured before the restore copy) or re-prefills.
//! - Active-lane fork: a request whose prompt shares a long prefix with a lane
//!   still decoding (the `/btw` shape) resumes from that lane's prompt/ring/live
//!   checkpoint in a free slot. Only completely filled 2 MiB pages are aliased
//!   (refcounted in `kv_vmm`); each range's partial tail page is copied into
//!   private pages, and the GDN/PLE checkpoint is copied as in CopyRing.
//!   Slot reuse privatizes aliased pages past the resume point before writing.
//!
//! Scope (MVP): TP=1, no lossless audit. Every other combination falls
//! back to the stock per-lane allocation with one notice + the
//! `velogb10_kv_vmm_fallback` gauge — never a boot refusal. When the pool is off or
//! full, every hook below is a no-op and behavior is the stock scheduler's.

use super::*;

/// Pure eligibility rule (unit-tested, no GPU): `Ok(Some(mode))` = may engage,
/// `Ok(None)` = not asked, `Err((reason, why))` = fall back with that notice.
/// Reason codes match `kv_vmm::fallback_reason` (1 = TP, 2 = unsupported model).
fn resolve_decision(
    asked: Option<crate::kv_vmm::Mode>,
    tp: bool,
    audit_on: bool,
    pool_bytes: Option<usize>,
) -> Result<Option<crate::kv_vmm::Mode>, (u64, &'static str)> {
    let Some(mode) = asked else { return Ok(None) };
    if tp {
        return Err((1, "this path serves the pool at TP=1 only (a lazy pool's page table \
                        must be identical on every rank)"));
    }
    if audit_on {
        return Err((2, "the lossless auditor's shadow slot needs the stock allocation"));
    }
    if mode == crate::kv_vmm::Mode::Lazy && pool_bytes.is_none() {
        return Err((2, "--kv-pool lazy requires --kv-pool-gb on this path"));
    }
    Ok(Some(mode))
}

/// Resolve `--kv-pool` for this scheduler boot. `Some` = the pool may engage
/// (construction can still fall back if the pool cannot be built or hold the lane
/// floors). Unsupported combinations record the one-line fallback notice here.
pub(super) fn kv_pool_resolve(gpu: &GpuModel, audit_on: bool) -> Option<crate::gpu::KvPoolRequest> {
    let asked = crate::kv_vmm::requested_mode();
    let pool_bytes = crate::kv_vmm::pool_bytes_from_opts();
    match resolve_decision(asked, gpu.tp_world() > 1, audit_on, pool_bytes) {
        Ok(Some(mode)) => Some(crate::gpu::KvPoolRequest { mode, pool_bytes }),
        Ok(None) => None,
        Err((reason, why)) => {
            let name = if asked == Some(crate::kv_vmm::Mode::Lazy) { "lazy" } else { "full" };
            crate::kv_vmm::note_fallback_once(reason, &format!(
                "--kv-pool {name} asked on the Qwen4 path, but {why}: served with the \
                 standard per-lane KV allocation; /metrics velogb10_kv_vmm_fallback"));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{pick_fork_candidate, resolve_decision, ActiveFork, FORK_MIN_REUSE};
    use crate::kv_vmm::Mode;

    fn cand(reuse: usize, kind: &'static str) -> ActiveFork {
        ActiveFork { src: 0, reuse, gdn_slot: 0, kind, images: Vec::new() }
    }

    #[test]
    fn fork_candidate_pick() {
        assert!(pick_fork_candidate(vec![]).is_none());
        // Below the completely-filled-page threshold: no fork.
        assert!(pick_fork_candidate(vec![cand(FORK_MIN_REUSE - 1, "fork-ckpt")]).is_none());
        // Deepest reuse wins; ties prefer the prompt checkpoint.
        let pick = pick_fork_candidate(vec![
            cand(100_000, "fork-ring"),
            cand(100_000, "fork-ckpt"),
            cand(50_000, "fork-live"),
        ]).unwrap();
        assert_eq!((pick.reuse, pick.kind), (100_000, "fork-ckpt"));
        let pick = pick_fork_candidate(vec![
            cand(100_000, "fork-ckpt"),
            cand(131_072, "fork-ring"),
        ]).unwrap();
        assert_eq!((pick.reuse, pick.kind), (131_072, "fork-ring"));
    }

    #[test]
    fn eligibility_matrix() {
        // Not asked: stock, no notice, whatever the topology.
        assert_eq!(resolve_decision(None, true, true, None), Ok(None));
        // The supported shape.
        assert_eq!(resolve_decision(Some(Mode::Lazy), false, false, Some(32 << 30)),
                   Ok(Some(Mode::Lazy)));
        assert_eq!(resolve_decision(Some(Mode::Full), false, false, None),
                   Ok(Some(Mode::Full)));
        // Unsupported combinations fall back (reason 1 = TP, 2 = model/config).
        assert_eq!(resolve_decision(Some(Mode::Lazy), true, false, Some(1)).unwrap_err().0, 1);
        assert_eq!(resolve_decision(Some(Mode::Full), true, false, None).unwrap_err().0, 1);
        assert_eq!(resolve_decision(Some(Mode::Lazy), false, true, Some(1)).unwrap_err().0, 2);
        assert_eq!(resolve_decision(Some(Mode::Lazy), false, false, None).unwrap_err().0, 2);
    }
}

/// Minimum shared prefix for an active-lane fork: below one QSA page of
/// tokens there is nothing completely filled to alias, and re-prefilling is
/// cheaper than the fork bookkeeping.
pub(super) const FORK_MIN_REUSE: usize = 8192;

/// A resumable checkpoint on a lane that is still decoding.
#[derive(Clone)]
pub(super) struct ActiveFork {
    pub src: usize,
    pub reuse: usize,
    /// State slot holding the GDN/PLE checkpoint at `reuse`.
    pub gdn_slot: usize,
    pub kind: &'static str,
    pub images: Vec<ImageIdentity>,
}

/// Pure candidate pick: deepest reuse wins, ties prefer the stable prompt
/// checkpoint over a ring entry over the live frontier.
fn pick_fork_candidate(cands: Vec<ActiveFork>) -> Option<ActiveFork> {
    fn rank(kind: &str) -> usize {
        match kind {
            "fork-ckpt" => 2,
            "fork-ring" => 1,
            _ => 0,
        }
    }
    cands.into_iter()
        .filter(|c| c.reuse >= FORK_MIN_REUSE)
        .max_by_key(|c| (c.reuse, rank(c.kind)))
}

impl BatchScheduler {
    fn kv_pool_lazy(&self) -> bool {
        self.gpu.kv_pool_lazy(&self.state)
    }

    /// Best prefix reuse the FREE slots already offer (ring/ckpt/live), the
    /// bar an active-lane fork must clear to be worth taking.
    fn free_reuse_best(&self, prompt: &[u32], req_imgs: &[ImageIdentity]) -> usize {
        let mut best = 0usize;
        for &sl in &self.free_slots {
            let live = common_prefix_len(&self.slot_cache[sl], prompt);
            if live == self.slot_cache[sl].len() && live < prompt.len()
                && images_compatible(&self.slot_cache_images[sl], req_imgs, live)
            {
                best = best.max(live);
            }
            let ckpt = common_prefix_len(&self.slot_ckpt_seq[sl], prompt);
            if ckpt == self.slot_ckpt_seq[sl].len() && ckpt < prompt.len()
                && images_compatible(&self.slot_ckpt_images[sl], req_imgs, ckpt)
            {
                best = best.max(ckpt);
            }
            if live > 0 {
                for &rlen in &self.slot_ring_len[sl] {
                    if rlen > 0 && rlen <= live && rlen < prompt.len()
                        && images_compatible(&self.slot_cache_images[sl], req_imgs, rlen)
                    {
                        best = best.max(rlen);
                    }
                }
            }
        }
        best
    }

    /// The deepest checkpoint on a still-decoding lane that this request can
    /// fork from, if it beats every free slot's reuse. The source lane keeps
    /// decoding: its sealed/QSA prefix pages are immutable, and the GDN/PLE
    /// checkpoint copy is stream-ordered before its next step.
    pub(super) fn active_fork_candidate(
        &self, req: &BatchRequest, req_imgs: &[ImageIdentity],
    ) -> Option<ActiveFork> {
        if !self.kv_pool_lazy() || !self.prefix_cache || req.prompt_logprobs
            || self.free_slots.is_empty() || req.prompt.len() <= FORK_MIN_REUSE
        {
            return None;
        }
        let plen = req.prompt.len();
        let mut cands = Vec::new();
        for lane in self.lanes.iter().flatten() {
            if lane.tp_cancelled || lane.tx.is_closed() {
                continue;
            }
            let src = lane.phys;
            let live_lcp = common_prefix_len(&self.slot_cache[src], &req.prompt);
            // Prompt checkpoint: the /btw shape — same prompt, new suffix,
            // while the original lane is still generating.
            let ckpt_len = self.slot_ckpt_seq[src].len();
            if ckpt_len > 0 && ckpt_len < plen
                && common_prefix_len(&self.slot_ckpt_seq[src], &req.prompt) == ckpt_len
                && images_compatible(&self.slot_ckpt_images[src], req_imgs, ckpt_len)
            {
                cands.push(ActiveFork {
                    src, reuse: ckpt_len, gdn_slot: self.prompt_ckpt_slot + src,
                    kind: "fork-ckpt", images: self.slot_ckpt_images[src].clone(),
                });
            }
            // Live frontier: the new prompt extends the committed sequence verbatim.
            let live_len = self.slot_cache[src].len();
            if live_len > 0 && live_len < plen && live_lcp == live_len
                && images_compatible(&self.slot_cache_images[src], req_imgs, live_len)
            {
                cands.push(ActiveFork {
                    src, reuse: live_len, gdn_slot: src,
                    kind: "fork-live", images: self.slot_cache_images[src].clone(),
                });
            }
            // Ring checkpoints inside the common prefix.
            if live_lcp > 0 {
                for (j, &rlen) in self.slot_ring_len[src].iter().enumerate() {
                    if rlen > 0 && rlen <= live_lcp && rlen < plen
                        && images_compatible(&self.slot_cache_images[src], req_imgs, rlen)
                    {
                        cands.push(ActiveFork {
                            src, reuse: rlen,
                            gdn_slot: self.ring_ckpt_slot + src * RING_CKPT_K + j,
                            kind: "fork-ring", images: self.slot_cache_images[src].clone(),
                        });
                    }
                }
            }
        }
        let cand = pick_fork_candidate(cands)?;
        (cand.reuse > self.free_reuse_best(&req.prompt, req_imgs)).then_some(cand)
    }

    /// Drop every piece of prefix bookkeeping that claims slot `phys`'s KV/GDN state
    /// holds a reusable prefix. Called when the slot's pages are evicted (contents
    /// gone) or an admission fails after the slot was wound back — a later matcher
    /// must never resume from state the slot no longer holds.
    pub(super) fn kv_pool_invalidate_slot(&mut self, phys: usize) {
        self.slot_cache[phys].clear();
        self.slot_ckpt_seq[phys].clear();
        self.slot_cache_images[phys].clear();
        self.slot_ckpt_images[phys].clear();
        self.slot_ckpt_first_tok[phys] = None;
        self.slot_ckpt_mtp_h[phys] = None;
        self.slot_ring_len[phys].fill(0);
        self.ring_cursor[phys] = 0;
        self.slot_dspark_len[phys] = 0;
        self.slot_mtp_primed_len[phys] = 0;
        if let Some(df2) = self.df2.as_mut() {
            df2.invalidate_slot_ring(phys);
        }
        if self.dspark.as_ref().and_then(|d| d.ring_slot()) == Some(phys) {
            if let Some(d) = self.dspark.as_mut() {
                d.invalidate_ring();
            }
        }
    }

    /// Free the pool pages of ONE idle slot (smallest mapped extent first, largest
    /// idle kept — `kv_pool_geom::victim_order`). The victim's cached conversation is
    /// archived into the PrefixPool before its pages drop (`protect_id` shields the
    /// entry an in-flight admission is about to restore). Ok(false) = nothing to free.
    fn kv_pool_evict_idle(&mut self, keep: &[usize], protect_id: Option<u64>) -> bool {
        if !self.kv_pool_lazy() {
            return false;
        }
        let floor = crate::gpu::kv_pool_geom::floor_extent(self.kv_stride);
        let mapped: Vec<usize> = (0..self.max_batch)
            .map(|s| self.gpu.kv_pool_mapped_rows(&self.state, s)).collect();
        // Busy = an active lane, the prefill cursor, or an explicit keep. Only slots
        // on the free list are idle candidates.
        let mut keep_mask = vec![true; self.max_batch];
        for &s in &self.free_slots {
            if s < self.max_batch && !keep.contains(&s) {
                keep_mask[s] = false;
            }
        }
        if let Some(c) = self.pf.as_ref() {
            if c.phys < self.max_batch {
                keep_mask[c.phys] = true;
            }
        }
        let Some(&victim) = crate::gpu::kv_pool_geom::victim_order(&mapped, &keep_mask, floor).first()
        else {
            return false;
        };
        let rows = mapped[victim];
        let cached = self.slot_cache[victim].len();
        let t0 = std::time::Instant::now();
        // Snapshot BEFORE drop: archive reads the victim's mapped prefix.
        self.archive_slot_to_pool(victim, protect_id);
        if let Err(e) = self.gpu.kv_pool_truncate(&mut self.state, victim, 0) {
            crate::reprintln!("[kv-vmm] evict idle slot {victim}: truncate failed ({e:#})");
            return false;
        }
        // Invalidate only after the pages are actually back: on truncate
        // failure the slot keeps its prefix record and mapped extent, so the
        // capacity stays accounted (and re-evictable) instead of leaking.
        self.kv_pool_invalidate_slot(victim);
        crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::reprintln!(
            "[kv-vmm] pool full: evicted idle slot {victim} ({rows} rows mapped, {cached} \
             cached tokens offered to the prefix pool) in {:.2} s",
            t0.elapsed().as_secs_f64());
        true
    }

    /// Map `phys` out to `rows`, evicting idle slots while the pool is full.
    /// False = exhausted with nothing idle left (the caller waits, ends the lane, or
    /// finishes the request `length`, per its context). No-op true when pool off/full.
    pub(super) fn kv_pool_room(&mut self, phys: usize, rows: usize, protect_id: Option<u64>) -> bool {
        if !self.kv_pool_lazy() {
            return true;
        }
        loop {
            match self.gpu.kv_pool_ensure(&mut self.state, phys, rows) {
                Ok(()) => return true,
                Err(e) if crate::kv_vmm::is_exhausted(&e) => {
                    if !self.kv_pool_evict_idle(&[phys], protect_id) {
                        return false;
                    }
                }
                Err(e) => {
                    crate::reprintln!("[kv-vmm] ensure slot {phys} rows {rows} failed ({e:#})");
                    return false;
                }
            }
        }
    }

    /// Admission gate for the run loop: can a `plen`-token prompt be admitted now?
    /// Evicts idle slots to make room. False means the pool is full of RUNNING lanes
    /// — the request waits at the queue head and retries after the next decode round
    /// (EXL3 `vmm_wait`). A prompt that can never fit the pool returns true so
    /// admission finishes it `length` immediately instead of queueing forever.
    pub(super) fn kv_pool_admit_gate(&mut self, req: &BatchRequest) -> bool {
        let plen = req.prompt.len();
        if !self.kv_pool_lazy() {
            return true;
        }
        if !self.gpu.kv_pool_fits_alone(&self.state, plen) {
            return true;
        }
        // An active-lane fork aliases its completely filled pages, so they
        // need no new pool allocation — credit them against the estimate or
        // a /btw request would wait for the very lane it could fork from.
        let req_imgs = request_image_identities(req.image_embeds.as_ref(), &req.image_spans);
        let fork = self.active_fork_candidate(req, &req_imgs);
        loop {
            let Some(free) = self.gpu.kv_pool_free_pages(&self.state) else { return true };
            // Worst-case free slot to grow. Admission does not pick the
            // cheapest slot: a miss/fork/pool restore takes pick_miss_slot's
            // coldest slot, so estimating with the warmest slot would admit a
            // prompt whose actual ensure then fails finish=length instead of
            // waiting for running lanes to drain (fits_alone already passed).
            let needed = self.free_slots.iter()
                .map(|&s| {
                    let need = self.gpu.kv_pool_pages_needed(&self.state, s, plen);
                    match &fork {
                        Some(f) => need.saturating_sub(self.gpu.kv_pool_alias_shared_pages(
                            &self.state, f.src, s, f.reuse,
                            self.gpu.sealkv_seal_end(&self.state, f.src))),
                        None => need,
                    }
                })
                .max()
                .unwrap_or(0);
            if free >= needed {
                return true;
            }
            if !self.kv_pool_evict_idle(&[], None) {
                return false;
            }
        }
    }

    /// Count/log a queue-head wait once per waiting request (EXL3 rule).
    pub(super) fn kv_pool_note_wait(&mut self, req: &BatchRequest) {
        let key = (req.received_at, req.prompt.len());
        if self.kv_pool_wait_key != Some(key) {
            self.kv_pool_wait_key = Some(key);
            crate::kv_vmm::WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::reprintln!(
                "[kv-vmm] the shared KV pool is full; a {}-token request waits for a \
                 running lane to finish", req.prompt.len());
        }
    }

    /// Decode map-ahead: ensure every active lane's extent covers its next
    /// speculative round (committed pos + verify block; margin/grid inside
    /// `kv_pool_ensure` also covers the seal lag). Lanes the pool cannot grow end
    /// here with finish=length and leave the round; survivors retry once their
    /// pages are evictable. Returns the surviving lane count (lanes stay
    /// front-packed). No-op when the pool is off/full.
    pub(super) fn kv_pool_decode_sweep(&mut self, mut b: usize) -> usize {
        if !self.kv_pool_lazy() || b == 0 {
            return b;
        }
        loop {
            let mut dead: Vec<usize> = Vec::new();
            for i in 0..b {
                let Some(l) = self.lanes[i].as_ref() else { continue };
                // A cancelled lane is torn down by the cancel sweep; do not grow it
                // (and never end it `length` instead of cancelling it).
                if l.tp_cancelled || l.tx.is_closed() {
                    continue;
                }
                let (phys, rows) = (l.phys, l.pos + crate::gpu::MAX_VERIFY);
                if !self.kv_pool_room(phys, rows, None) {
                    dead.push(i);
                }
            }
            if dead.is_empty() {
                return b;
            }
            // End the dead lanes (compaction's teardown, finish=length) and compact.
            let mut write = 0usize;
            for i in 0..b {
                if dead.contains(&i) {
                    let lane = self.lanes[i].take().unwrap();
                    crate::reprintln!(
                        "[kv-vmm] slot {}: the shared KV pool is full and no idle lane can \
                         be evicted — request ended at position {} (finish=length)",
                        lane.phys, lane.pos);
                    crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if lane.df2_primed && !lane.df2_stale {
                        if let Some(df2) = self.df2.as_mut() {
                            self.gpu.record_df2_pack_and_wait_on(df2.stream_raw());
                            let _ = df2.flush_pending_slot(lane.phys);
                        }
                    }
                    self.free_slots.push(lane.phys);
                    let _ = lane.tx.send(TokEvent::Finish { reason: "length".to_string() });
                    if let Some(d) = self.step_dump.as_mut() { d.job_end(); }
                } else {
                    self.lanes[write] = self.lanes[i].take();
                    write += 1;
                }
            }
            self.resident_dirty = true;
            b = write;
            if b == 0 {
                return 0;
            }
            // Loop: survivors retry with the ended lanes' slots now evictable.
        }
    }
}
