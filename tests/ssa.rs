use starlight_compiler::{build_ssa, compile_to_ssa_dump};

fn ssa_dump(source: &str) -> String {
    match compile_to_ssa_dump(source) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn dumps_minimal_main_ssa() {
    let dump = ssa_dump("int main(){ return 0; }");
    assert!(dump.contains("ssa module"));
    assert!(dump.contains("ssa fn main() -> i32"));
    assert!(dump.contains("return i32:0"));
}

#[test]
fn inserts_phi_for_scalar_join() {
    let dump = ssa_dump(
        r#"
        int main() {
            int x = 0;
            if (getint()) {
                x = 1;
            } else {
                x = 2;
            }
            return x;
        }
        "#,
    );
    assert!(dump.contains(" = phi "));
    assert!(dump.contains("return $"));
}

#[test]
fn keeps_arrays_as_places_and_promotes_scalar_index() {
    let dump = ssa_dump(
        r#"
        int main() {
            int a[4] = {1, 2};
            int i = 1;
            return a[i];
        }
        "#,
    );
    assert!(dump.contains("zero_init.i32 %"));
    assert!(dump.contains("[$"));
}

#[test]
fn builds_ssa_for_all_functional_cases() {
    let handle = match std::thread::Builder::new()
        .name("ssa-functional-cases".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(builds_ssa_for_all_functional_cases_inner)
    {
        Ok(handle) => handle,
        Err(err) => panic!("failed to spawn SSA functional test thread: {err}"),
    };
    match handle.join() {
        Ok(()) => {}
        Err(_) => panic!("SSA functional test thread panicked"),
    }
}

fn builds_ssa_for_all_functional_cases_inner() {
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
        if let Err(err) = build_ssa(&source) {
            panic!("SSA build failed for '{}': {err}", path.display());
        }
        checked += 1;
    }
    assert!(checked > 0);
}
