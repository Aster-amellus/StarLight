use starlight_compiler::{build_mir, compile_to_mir_dump};

fn mir_dump(source: &str) -> String {
    match compile_to_mir_dump(source) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn dumps_minimal_main_mir() {
    let dump = mir_dump("int main(){ return 0; }");
    assert!(dump.contains("mir module"));
    assert!(dump.contains("mir fn main() -> i32"));
    assert!(dump.contains("return i32:0"));
}

#[test]
fn lowers_control_flow_to_blocks() {
    let dump = mir_dump(
        r#"
        int main() {
            int i = 0;
            int acc = 0;
            while (i < 4) {
                if (i % 2) {
                    acc = acc + i;
                }
                i = i + 1;
            }
            return acc;
        }
        "#,
    );
    assert!(dump.contains("bb0:"));
    assert!(dump.contains("switch copy"));
    assert!(dump.contains("goto bb"));
    assert!(dump.contains("rem.i32"));
}

#[test]
fn lowers_short_circuit_without_eager_binary_and_or() {
    let dump = mir_dump(
        r#"
        int main() {
            int a = 1;
            int b = 0;
            return a && (b || a);
        }
        "#,
    );
    assert!(dump.contains("switch copy"));
    assert!(dump.contains("i32:1"));
    assert!(dump.contains("i32:0"));
}

#[test]
fn lowers_calls_and_array_initializers() {
    let dump = mir_dump(
        r#"
        int main() {
            int a[4] = {1, 2};
            putarray(4, a);
            return a[1];
        }
        "#,
    );
    assert!(dump.contains("zero_init.i32"));
    assert!(dump.contains("call putarray"));
    assert!(dump.contains("addr_of"));
    assert!(dump.contains("[i32:1 * 1].i32"));
}

#[test]
fn builds_mir_for_all_functional_cases() {
    let handle = match std::thread::Builder::new()
        .name("mir-functional-cases".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(builds_mir_for_all_functional_cases_inner)
    {
        Ok(handle) => handle,
        Err(err) => panic!("failed to spawn MIR functional test thread: {err}"),
    };
    match handle.join() {
        Ok(()) => {}
        Err(_) => panic!("MIR functional test thread panicked"),
    }
}

fn builds_mir_for_all_functional_cases_inner() {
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
        if let Err(err) = build_mir(&source) {
            panic!("MIR build failed for '{}': {err}", path.display());
        }
        checked += 1;
    }
    assert!(checked > 0);
}
