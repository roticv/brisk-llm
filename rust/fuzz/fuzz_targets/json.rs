//! Any request body through the JSON parser (nlohmann's, ported): it must parse or
//! fail with an error, and what parses must dump the same after a round trip.
//! Run: cargo +nightly fuzz run json -- -max_len=4096
#![no_main]

use brisk_rs::chat::json;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(value) = json::parse_or_error(data) else {
        return;
    };
    // Dumping fails only on strings that are not UTF-8 (nlohmann's type_error.316).
    let Ok(dumped) = json::dump(&value) else {
        return;
    };
    let again = json::parse(&dumped).expect("a dump parses");
    assert_eq!(
        json::dump(&again).expect("a reparsed dump dumps"),
        dumped,
        "dump is not stable"
    );
});
