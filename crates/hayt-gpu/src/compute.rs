//! Compute pipelines built from HLSL at run time.
//!
//! The root signature is serialized here from [`Param`]s instead of
//! being embedded with `[RootSignature]`: Wine's HLSL compiler
//! (vkd3d-shader) ignores that attribute ("W5302: Ignoring unknown
//! attribute") and writes no root signature part, so under Wine creating a
//! root signature from the shader's bytecode fails with `E_FAIL`. The
//! signature is version 1.1 with no flags, as Microsoft's compilers build
//! it from an HLSL root signature string.







