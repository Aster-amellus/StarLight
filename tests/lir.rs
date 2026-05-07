use starlight_compiler::{CompileOptions, build_lir, compile_to_lir_dump};

fn lir_dump(source: &str) -> String {
    match compile_to_lir_dump(source, CompileOptions::default()) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn dumps_minimal_lir() {
    let dump = lir_dump("int main(){ return 0; }");
    assert!(dump.contains("lir module"));
    assert!(dump.contains("lir fn main() -> i32"));
    assert!(dump.contains("vregs:"));
    assert!(dump.contains("return i32:0"));
}

#[test]
fn lowers_scalars_to_vregs_and_arrays_to_frame_objects() {
    let dump = lir_dump(
        r#"
        int main() {
            int x = 1;
            int a[4] = {1, 2};
            putarray(4, a);
            return x + a[1];
        }
        "#,
    );
    assert!(dump.contains("%v"));
    assert!(dump.contains("frame_objects:"));
    assert!(dump.contains("%fo"));
    assert!(dump.contains("[i32; 4]"));
    assert!(dump.contains("zero_mem.i32"));
    assert!(dump.contains("call putarray"));
}

#[test]
fn builds_lir_for_all_functional_cases() {
    let handle = match std::thread::Builder::new()
        .name("lir-functional-cases".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(builds_lir_for_all_functional_cases_inner)
    {
        Ok(handle) => handle,
        Err(err) => panic!("failed to spawn LIR functional test thread: {err}"),
    };
    match handle.join() {
        Ok(()) => {}
        Err(_) => panic!("LIR functional test thread panicked"),
    }
}

fn builds_lir_for_all_functional_cases_inner() {
    let cases_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Test_Cases/functional");
    let entries = match std::fs::read_dir(&cases_dir) {
        Ok(entries) => entries,
        Err(err) => panic!("failed to read '{}': {err}", cases_dir.display()),
    };
    let mut checked = 0usize;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) => panic!("failed to read case entry: {err}"),
        };
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("sy") {
            continue;
        }
        let source = match std::fs::read_to_string(&path) {
            Ok(source) => source,
            Err(err) => panic!("failed to read '{}': {err}", path.display()),
        };
        if let Err(err) = build_lir(&source, CompileOptions { optimize: true }) {
            panic!("LIR build failed for '{}': {err}", path.display());
        }
        checked += 1;
    }
    assert!(checked > 0);
}
