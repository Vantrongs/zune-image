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
