fn main() {
    if std::env::var_os("CARGO_FEATURE_TENSORRT").is_none() {
        return;
    }
    println!("cargo:rerun-if-changed=compiler.cpp");
    println!("cargo:rerun-if-env-changed=TRT_HEADERS");
    let headers = std::env::var("TRT_HEADERS").unwrap_or_else(|_| "/headers".into());
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("compiler.cpp")
        .flag("-isystem")
        .flag(headers)
        .compile("compiler");
    println!("cargo:rustc-link-search=native=/opt/nvidia");
    for library in ["nvinfer", "nvonnxparser", "cudart"] {
        println!("cargo:rustc-link-lib={library}");
    }
}
