// o shim mora em src/lib/gpu_shim.cpp, com o caminho GPU sob ARCH_GPU.
//
// attn_l1_ds_ref: a double precision dS reference for the L1 attention
// backward. It decides a question that the single precision finite difference
// cannot. See attn_l1_ds_ref.md, and run gpu/attn_l1_ds_ref.sbatch.
