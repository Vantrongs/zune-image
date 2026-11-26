use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::JpegDecoder;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

// SAFETY: forwards to `System`, only counting.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from this allocator, which takes it from `System`.
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn count(size: usize) {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        LARGEST.set(LARGEST.get().max(size));
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn baseline_replay_without_expanded_table_allocation() {
    let mut decoder = JpegDecoder::new(ZCursor::new(include_bytes!("images/optimized-24x16.jpg").as_slice()));
    COUNTING.set(true);
    decoder.decode_headers().unwrap();
    let pixels = decoder.decode().unwrap();
    assert_eq!(decoder.decode().unwrap(), pixels);
    COUNTING.set(false);
    // Even one bank contains eight 512-entry i32 lookup arrays.
    assert!(LARGEST.get() < 8 * 512 * 4, "largest allocation: {}", LARGEST.get());
}
