use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_pollard-rho-mc"))
}

#[test]
fn cli_exits_nonzero_on_invalid_args() {
    let out = bin().arg("--unknown-flag").output().expect("spawn binary");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown flag '--unknown-flag'"));
}

#[test]
fn cli_exits_nonzero_when_thread_pool_build_fails() {
    // 4 EiB minimum thread stack exceeds 64-bit user virtual address space so pthread creation fails immediately.
    let out = bin()
        .env("RUST_MIN_STACK", "4611686018427387904")
        .args(["--challenge", "15", "--workers", "1"])
        .output()
        .expect("spawn binary");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("failed to create thread pool:"));
}

#[test]
fn cli_formats_text_output_for_simd_primes_and_scalar_unfactored() {
    let ok_simd = bin()
        .args([
            "--challenge",
            "8051",
            "--bits",
            "64",
            "--workers",
            "2",
            "--batch-size",
            "64",
            "--strategy",
            "simd",
            "--format",
            "text",
        ])
        .output()
        .expect("spawn binary");
    assert!(ok_simd.status.success());
    let stdout = String::from_utf8_lossy(&ok_simd.stdout);
    assert!(stdout.contains("Strategy: simd"));
    assert!(stdout.contains("[prime] 83 ^ 1"));
    assert!(stdout.contains("[prime] 97 ^ 1"));

    let unfactored = bin()
        .args([
            "--challenge",
            "3127",
            "--workers",
            "1",
            "--max-batches",
            "0",
            "--strategy",
            "scalar",
            "--format",
            "text",
        ])
        .output()
        .expect("spawn binary");
    assert!(unfactored.status.success());
    let stdout_unf = String::from_utf8_lossy(&unfactored.stdout);
    assert!(stdout_unf.contains("Strategy: scalar"));
    assert!(stdout_unf.contains("[unfactored-composite] 3127 ^ 1"));
}

#[test]
fn cli_formats_csv_output() {
    let csv = bin()
        .args([
            "--challenge",
            "15",
            "--workers",
            "1",
            "--strategy",
            "simd",
            "--format",
            "csv",
        ])
        .output()
        .expect("spawn binary");
    assert!(csv.status.success());
    let stdout = String::from_utf8_lossy(&csv.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines[0],
        "bits,strategy,workers,batch_size,batches,approx_steps,steps_per_sec,elapsed_ms,factors"
    );
    assert!(lines[1].ends_with("\"3^1;5^1\""));
}
