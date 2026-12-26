use cargo_gpu_install::install::Install;
use cargo_gpu_install::spirv_builder::{Capability, ShaderPanicStrategy, SpirvMetadata};
use std::path::PathBuf;

pub fn main() -> anyhow::Result<()> {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let crate_path = [manifest_dir, "..", "larma-shaders"]
        .iter()
        .copied()
        .collect::<PathBuf>();

    let target = "spirv-unknown-vulkan1.3";
    let install = Install::from_shader_crate(crate_path.clone())
        .within_build_script()
        .run()?;
    let mut builder = install
        .to_spirv_builder(crate_path, target)
        .capability(Capability::Float16)
        .capability(Capability::Int8)
        .capability(Capability::Int16)
        .capability(Capability::GroupNonUniform)
        .capability(Capability::GroupNonUniformShuffle)
        .capability(Capability::GroupNonUniformArithmetic)
        .capability(Capability::GroupNonUniformVote)
        .capability(Capability::PhysicalStorageBufferAddresses)
        .capability(Capability::VulkanMemoryModel)
        .capability(Capability::VulkanMemoryModelDeviceScope)
        .extension("SPV_KHR_cooperative_matrix")
        .shader_panic_strategy(ShaderPanicStrategy::SilentExit)
        .spirv_metadata(SpirvMetadata::Full);
    builder.build_script.defaults = true;

    let compile_result = builder.build()?;
    let artifact = compile_result.module.unwrap_single();

    println!("cargo::rustc-env=SHADER_SPV_PATH={}", artifact.display());
    Ok(())
}
