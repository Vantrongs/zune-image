use zune_core::bytestream::{ZByteReaderTrait, ZCursor};

#[test]
fn empty_and_exhausted_cursors_do_not_call_select() {
    for data in [b"".as_slice(), b"abc"] {
        let mut cursor = ZCursor::new(data);
        if !data.is_empty() {
            assert_eq!(
                cursor.consume_buffered(|b| b.len()).unwrap(),
                Some(data.len())
            );
        }
        assert_eq!(
            cursor.consume_buffered(|_| panic!("empty buffer")).unwrap(),
            None
        );
        assert_eq!(cursor.z_position().unwrap(), data.len() as u64);
    }
}

#[test]
fn cursor_at_max_position_is_exhausted() {
    use zune_core::bytestream::ZSeekFrom;
    let mut cursor = ZCursor::new(b"abc");
    cursor.z_seek(ZSeekFrom::Start(usize::MAX as u64)).unwrap();
    assert!(cursor.is_eof().unwrap());
    assert_eq!(cursor.read_bytes(&mut [0]).unwrap(), 0);
    assert_eq!(cursor.read_byte_no_error(), 0);
    assert_eq!(cursor.z_position().unwrap(), usize::MAX as u64);
}
