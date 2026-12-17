use std::path::PathBuf;
use std::process::Command;

fn main() {
    let sdk = std::env::var("VULKAN_SDK").expect("VULKAN_SDK is not set; install the Vulkan SDK");
    let glslc = PathBuf::from(sdk).join("Bin").join("glslc.exe");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for name in ["render", "resolve", "ballast", "medsize"] {
        let src = format!("shaders/{name}.comp");
        println!("cargo:rerun-if-changed={src}");
        let status = Command::new(&glslc)
            .args([&src, "-O", "--target-env=vulkan1.2", "-o"])
            .arg(out.join(format!("{name}.spv")))
            .status()
            .expect("could not run glslc");
        assert!(status.success(), "glslc failed on {src}");
    }
}
