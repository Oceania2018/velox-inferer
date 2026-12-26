//! Weights that wait in pinned system RAM while their model is unused.

use velox_core::{Backend, Error, Result};

/// Weight buffers moved between device memory and pinned system RAM (see
/// [`crate::qwen3_embed::Qwen3Embed::park`]). The pinned copies are made at load and kept, so
/// parking only swaps buffers and never allocates.
pub(crate) struct Parking<B: Backend> {
    parked: Vec<usize>,
    /// Bytes of the parked buffers.
    bytes: u64,
    copies: Vec<Option<B::Buffer>>,
}

impl<B: Backend> Parking<B> {
    pub(crate) fn new() -> Self {
        Parking { parked: Vec::new(), bytes: 0, copies: Vec::new() }
    }

    /// Makes the pinned copies of `parents`. Does nothing on a backend without pinned memory
    /// ([`Self::park`] then reports it).
    pub(crate) fn prepare(&mut self, b: &B, parents: &[B::Buffer]) -> Result<()> {
        self.copies.resize_with(parents.len(), || None);
        for (i, parent) in parents.iter().enumerate() {
            if b.host_bytes(parent).is_some() {
                continue;
            }
            let len = b.len(parent);
            let mut h = b.alloc_host(len)?;
            if b.host_bytes(&h).is_none() {
                break;
            }
            b.copy(parent, 0, &mut h, 0, len)?;
            self.copies[i] = Some(h);
        }
        b.synchronize()
    }

    pub(crate) fn park(&mut self, b: &B, parents: &mut [B::Buffer]) -> Result<u64> {
        if !self.parked.is_empty() {
            return Ok(0);
        }
        self.copies.resize_with(parents.len(), || None);
        b.synchronize()?;
        let mut freed = 0u64;
        for (i, parent) in parents.iter_mut().enumerate() {
            if b.host_bytes(parent).is_some() {
                continue; // already in system RAM (the token embedding)
            }
            let len = b.len(parent);
            let host = match self.copies[i].take() {
                Some(h) => h,
                None => {
                    let mut h = b.alloc_host(len)?;
                    if b.host_bytes(&h).is_none() {
                        return Err(Error::Unsupported("park: no pinned system memory".into()));
                    }
                    b.copy(parent, 0, &mut h, 0, len)?;
                    h
                }
            };
            let dev = std::mem::replace(parent, host);
            // The copy has read it before it goes.
            b.synchronize()?;
            drop(dev);
            freed += 4 * len as u64;
            self.parked.push(i);
            self.bytes += 4 * len as u64;
            velox_core::parked::parked(4 * len as u64);
        }
        Ok(freed)
    }

    pub(crate) fn unpark(&mut self, b: &B, parents: &mut [B::Buffer]) -> Result<u64> {
        b.in_weight_memory(|| self.unpark_inner(b, parents))
    }

    fn unpark_inner(&mut self, b: &B, parents: &mut [B::Buffer]) -> Result<u64> {
        let mut bytes = 0u64;
        // A matrix leaves the parked list only once it is back: on failure the rest stay parked.
        while let Some(&i) = self.parked.last() {
            let len = b.len(&parents[i]);
            let mut dev = b.alloc(len)?;
            b.copy(&parents[i], 0, &mut dev, 0, len)?;
            self.copies[i] = Some(std::mem::replace(&mut parents[i], dev));
            self.parked.pop();
            self.bytes -= 4 * len as u64;
            bytes += 4 * len as u64;
            velox_core::parked::unparked(4 * len as u64);
        }
        b.synchronize()?;
        Ok(bytes)
    }

    /// Whether nothing is parked.
    pub(crate) fn is_empty(&self) -> bool {
        self.parked.is_empty()
    }

    pub(crate) fn has_copies(&self) -> bool {
        self.copies.iter().any(Option::is_some)
    }

    /// Device memory [`Self::unpark`] will take.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}
