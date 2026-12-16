fn main() {
    println!("cargo:rerun-if-changed=trt.cpp");
    println!("cargo:rerun-if-env-changed=TRT_HEADERS");
    let headers = std::env::var("TRT_HEADERS").unwrap_or_else(|_| "/headers".to_owned());
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("trt.cpp")
        .flag("-isystem")
        .flag(&headers)
        .compile("trt");
    println!("cargo:rustc-link-search=native=/opt/nvidia");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=dl");
}
