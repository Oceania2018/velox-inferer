//! Workspace buffers whose rows past a short head are backed only while a wide step needs them.
//!
//! A model's prefill workspace holds every buffer at the prefill chunk's rows, but decode and
//! verify steps use a few rows of them: on Qwen4-35B-A3B at a 4096-token chunk about 1.4 GiB sat
//! idle between prompts. Here each such buffer is a reserved address range: its first chunks
//! (the head, `head_rows` rows) are always mapped to physical memory of its own; the rest is
//! mapped on demand, before a wide step, to physical chunks lent by someone else (the expert
//! cache's tail), and unmapped again when decode no longer needs them. Physical chunks only move
//! between mappings, so no step allocates from the driver, and addresses never change (graphs
//! recorded over the buffers stay valid).
//!
//! Layout. Buffers are declared in groups and regions: buffers of one group are disjoint;
//! groups of one region overlay each other (phases never live together, see the workspace's
//! overlay). Each buffer's chunks have fixed places in a pool laid out for the most rows, so
//! growing the backed rows only maps new chunks; a pool place gets a physical chunk the first
//! time any buffer mapping it needs one.

use velox_core::{Backend, Error, Result};

/// One buffer: f32 slots per row, its chunks (all rows), its head chunks, its first pool place.
#[derive(Clone, Copy, Debug)]
struct Spec {
    row_slots: usize,
    total: usize,
    head: usize,
    base: usize,
}

/// Pool places by region and group: a group's buffers follow each other, a group starts where
/// its region starts, and a region starts past the largest group of the one before.
#[derive(Default)]
struct Layout {
    region_base: usize,
    cursor: usize,
    region_len: usize,
}

impl Layout {
    fn group(&mut self) {
        self.region_len = self.region_len.max(self.cursor - self.region_base);
        self.cursor = self.region_base;
    }

    fn region(&mut self) {
        self.group();
        self.region_base += self.region_len;
        self.cursor = self.region_base;
        self.region_len = 0;
    }

    /// The first place of the next buffer, `total` places long.
    fn place(&mut self, total: usize) -> usize {
        let at = self.cursor;
        self.cursor += total;
        at
    }

    /// Places in all, after the last buffer.
    fn finish(&mut self) -> usize {
        self.region();
        self.region_base
    }
}

/// A pool place: no chunk yet, a chunk of the head (owned), or a lent one.
enum Place<C> {
    Empty,
    Own(C),
    Lent(C),
}

pub struct Elastic<B: Backend> {
    /// f32 slots of one physical chunk.
    chunk: usize,
    head_rows: usize,
    max_rows: usize,
    /// Rows mapped now (`head_rows` when nothing is lent).
    rows: usize,
    specs: Vec<Spec>,
    pool: Vec<Place<B::Chunk>>,
    layout: Layout,
    zero: B::Buffer,
}

/// Rows wide steps map in steps of, so a prompt's chunks rarely grow the mapping twice, and
/// tile-padded kernel reads past the step's rows stay in mapped memory.
pub const ROW_STEP: usize = 512;

impl<B: Backend> Elastic<B> {
    /// `None` without virtual memory: the caller allocates whole buffers.
    pub fn new(b: &B, max_rows: usize, head_rows: usize) -> Result<Option<Self>> {
        let chunk = b.vm_chunk_len();
        if chunk == 0 || max_rows <= head_rows {
            return Ok(None);
        }
        Ok(Some(Elastic {
            chunk,
            head_rows,
            max_rows,
            rows: head_rows,
            specs: Vec::new(),
            pool: Vec::new(),
            layout: Layout::default(),
            zero: b.alloc(chunk)?,
        }))
    }

    /// Chunks of `s` that `rows` rows take.
    fn chunks_at(&self, s: &Spec, rows: usize) -> usize {
        (rows.min(self.max_rows) * s.row_slots)
            .div_ceil(self.chunk)
            .min(s.total)
    }

    /// Starts a new group in the current region: its buffers overlay the previous group's.
    pub fn group(&mut self) {
        self.layout.group();
    }

    /// Starts a new region: its buffers share memory with no earlier buffer.
    pub fn region(&mut self) {
        self.layout.region();
    }

    /// A buffer of `max_rows` rows of `row_slots` f32 slots, its head mapped and zeroed.
    pub fn buf(&mut self, b: &B, row_slots: usize) -> Result<B::Buffer> {
        let len = (self.max_rows * row_slots).max(1);
        let mut buf = b.alloc_virtual(len)?;
        let total = len.div_ceil(self.chunk);
        let mut s = Spec {
            row_slots,
            total,
            head: 0,
            base: self.layout.place(total),
        };
        s.head = self.chunks_at(&s, self.head_rows).max(1);
        if self.pool.len() < s.base + total {
            self.pool.resize_with(s.base + total, || Place::Empty);
        }
        for j in 0..s.head {
            let p = s.base + j;
            if let Place::Empty = self.pool[p] {
                self.pool[p] = Place::Own(b.alloc_chunk()?);
            }
            let Place::Own(c) = &self.pool[p] else {
                unreachable!("heads only map own chunks")
            };
            b.map_chunk(&mut buf, j, c)?;
            b.copy(&self.zero, 0, &mut buf, j * self.chunk, self.chunk.min(len - j * self.chunk))?;
        }
        self.specs.push(s);
        Ok(buf)
    }

    /// Ends the layout (after the last buffer).
    pub fn finish(&mut self) {
        let n = self.layout.finish();
        self.pool.resize_with(n, || Place::Empty);
    }

    /// Buffers declared, in order.
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    pub fn head_rows(&self) -> usize {
        self.head_rows
    }

    /// Rows every buffer has mapped now.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Pool places past the heads: the most chunks [`Self::back_rows`] borrows.
    pub fn max_lent(&self) -> usize {
        self.pool
            .iter()
            .filter(|p| !matches!(p, Place::Own(_)))
            .count()
    }

    /// The rows a step of `tokens` rows maps: whole [`ROW_STEP`]s, at least the head, at most
    /// all.
    pub fn rows_for(&self, tokens: usize) -> usize {
        tokens
            .next_multiple_of(ROW_STEP)
            .clamp(self.head_rows, self.max_rows)
    }

    /// Maps at least `tokens` rows of every buffer (`bufs` in declaration order), taking the
    /// chunks it lacks from `lend` (called once, with how many). New rows are zeroed.
    pub fn back_rows(
        &mut self,
        b: &B,
        bufs: &mut [&mut B::Buffer],
        tokens: usize,
        lend: impl FnOnce(usize) -> Result<Vec<B::Chunk>>,
    ) -> Result<()> {
        self.check(bufs)?;
        let rows = self.rows_for(tokens);
        if rows <= self.rows {
            return Ok(());
        }
        // Places the new rows map that hold no chunk yet.
        let mut need: Vec<usize> = Vec::new();
        for s in &self.specs {
            for j in self.chunks_at(s, self.rows).max(s.head)..self.chunks_at(s, rows) {
                if let Place::Empty = self.pool[s.base + j] {
                    need.push(s.base + j);
                }
            }
        }
        need.sort_unstable();
        need.dedup();
        let got = lend(need.len())?;
        if got.len() != need.len() {
            return Err(Error::Shape(format!(
                "elastic workspace: {} chunks lent, {} needed",
                got.len(),
                need.len()
            )));
        }
        for (p, c) in need.into_iter().zip(got) {
            self.pool[p] = Place::Lent(c);
        }
        for (s, buf) in self.specs.iter().zip(bufs.iter_mut()) {
            let len = b.len(buf);
            for j in self.chunks_at(s, self.rows).max(s.head)..self.chunks_at(s, rows) {
                let (Place::Lent(c) | Place::Own(c)) = &self.pool[s.base + j] else {
                    unreachable!("every place mapped here holds a chunk")
                };
                b.map_chunk(buf, j, c)?;
                let off = j * self.chunk;
                b.copy(&self.zero, 0, buf, off, self.chunk.min(len - off))?;
            }
        }
        self.rows = rows;
        Ok(())
    }

    /// Unmaps every buffer past its head and hands the lent chunks to `give`. The caller has
    /// made sure nothing queued still reads the rows.
    pub fn release(
        &mut self,
        b: &B,
        bufs: &mut [&mut B::Buffer],
        give: impl FnOnce(Vec<B::Chunk>) -> Result<()>,
    ) -> Result<()> {
        self.check(bufs)?;
        if self.rows <= self.head_rows {
            return Ok(());
        }
        for (s, buf) in self.specs.iter().zip(bufs.iter_mut()) {
            for j in s.head..self.chunks_at(s, self.rows) {
                b.unmap_chunk(buf, j)?;
            }
        }
        let mut lent = Vec::new();
        for p in &mut self.pool {
            if let Place::Lent(_) = p {
                let Place::Lent(c) = std::mem::replace(p, Place::Empty) else {
                    unreachable!()
                };
                lent.push(c);
            }
        }
        self.rows = self.head_rows;
        give(lent)
    }

    fn check(&self, bufs: &[&mut B::Buffer]) -> Result<()> {
        if bufs.len() != self.specs.len() {
            return Err(Error::Shape(format!(
                "elastic workspace: {} buffers, {} declared",
                bufs.len(),
                self.specs.len()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_overlay_and_regions_stack() {
        let mut l = Layout::default();
        // Region 0: group A (3 + 1 places), group B (2): B overlays A.
        assert_eq!((l.place(3), l.place(1)), (0, 3));
        l.group();
        assert_eq!(l.place(2), 0);
        // Region 1 starts past region 0's largest group.
        l.region();
        assert_eq!(l.place(1), 4);
        assert_eq!(l.finish(), 5);
    }

    #[test]
    fn rows_round_to_steps_within_bounds() {
        let r = |t: usize, head: usize, max: usize| t.next_multiple_of(ROW_STEP).clamp(head, max);
        assert_eq!(r(1, 512, 4096), 512);
        assert_eq!(r(513, 512, 4096), 1024);
        assert_eq!(r(4096, 512, 4096), 4096);
        assert_eq!(r(5000, 512, 4096), 4096);
    }
}
