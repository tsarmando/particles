//! Thin layer over rayon so the rest of the crate is written once and still
//! builds single-threaded (e.g. for WebAssembly) with the `parallel`
//! feature off.
//!
//! Every parallel loop here writes only to its own output slot, and each
//! slot's value is computed in a fixed order, so results are bitwise
//! identical for any number of threads.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// True when built with multithreading.
pub const PARALLEL: bool = cfg!(feature = "parallel");

/// `(0..n).map(f).collect()`, in parallel when enabled.
pub fn map_range<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    #[cfg(feature = "parallel")]
    {
        (0..n).into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n).map(f).collect()
    }
}

/// Call `f(i, chunk_i)` for each `chunk`-sized piece of `data`, in parallel when enabled.
pub fn for_each_chunk_mut<T, F>(data: &mut [T], chunk: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    #[cfg(feature = "parallel")]
    {
        data.par_chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
    }
    #[cfg(not(feature = "parallel"))]
    {
        data.chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
    }
}

/// Number of worker threads that parallel loops will use.
pub fn threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

/// Set the global thread count (call once, before any parallel work).
/// Returns an error if the pool was already initialized or threading is off.
pub fn set_threads(n: usize) -> Result<(), String> {
    #[cfg(feature = "parallel")]
    {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "parallel"))]
    {
        if n == 1 { Ok(()) } else { Err("built without the `parallel` feature".into()) }
    }
}
