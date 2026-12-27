// SPDX-License-Identifier: AGPL-3.0-only
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto = "../../proto/cluster_mesh.proto";
    let attach = "../../proto/attach.proto";
    println!("cargo:rerun-if-changed={proto}");
    println!("cargo:rerun-if-changed={attach}");
    println!("cargo:rerun-if-env-changed=PROTOC");
    // protoc from PROTOC when set, else the vendored binary: builds need no system protobuf
    if std::env::var_os("PROTOC").is_none() {
        std::env::set_var("PROTOC", protoc_bin_vendored::protoc_bin_path()?);
    }
    tonic_prost_build::configure()
        .build_client(true)
        .build_server(true)
        .compile_protos(&[proto], &["../../proto"])?;
    // the attach protocol's frames (devices/), messages only
    tonic_prost_build::configure()
        .build_client(false)
        .build_server(false)
        .compile_protos(&[attach], &["../../proto"])?;
    Ok(())
}
