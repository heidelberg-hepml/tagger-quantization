import json

from cost_estimate.estimate import estimate_energy

ARCHNAMES = [
    "transformer",
    "particletransformer",
    "llocatransformer",
    "lgatr-slim",
]
DTYPES = [
    ("float32", "float32"),
    ("float16", "float16"),
    ("float8", "float8"),
    ("float8", "ternary"),
    ("int8", "int8"),
    ("int8", "ternary"),
]


def get_arch_kwargs(arch):
    if arch == "transformer":
        return "transformer", dict(blocks=12, channels=128, mlp_ratio=2)
    elif arch == "particletransformer":
        return "particletransformer", dict(
            blocks=8, blocks_cls=2, channels=128, channels_pair=64, layers_pair=3, mlp_ratio=4
        )
    elif arch == "llocatransformer":
        return "llocatransformer", dict(
            blocks=12,
            channels=128,
            mlp_ratio=2,
            channels_framesnet=32,
            layers_framesnet=2,
            hidden_v_fraction=0.25,
        )
    elif arch == "lgatr-slim":
        return "lgatr-slim", dict(blocks=12, channels_v=32, channels_s=96, mlp_ratio=4)
    else:
        raise ValueError(f"Unknown architecture: {arch}")


def main(save=True):
    results = dict()
    for seqlen in [50]:
        for archname in ARCHNAMES:
            arch, arch_kwargs = get_arch_kwargs(archname)
            arch_kwargs["seqlen"] = seqlen

            results_sub = dict()
            for dtype_a, dtype_w in DTYPES:
                dtype_default = dtype_a if dtype_a == "float32" else "float16"
                if arch == "llocatransformer":
                    # the framesnet does not use automatic mixed precision
                    arch_kwargs["framesnet_fp"] = dtype_a == "float16"
                results_subsub = []
                for mode in ["Horowitz", "A100-estimate", "H100-estimate"]:
                    energy = estimate_energy(
                        arch,
                        arch_kwargs,
                        dtype_default=dtype_default,
                        dtype_a=dtype_a,
                        dtype_w=dtype_w,
                        dtype_fp="float32",
                        mode=mode,
                    )
                    results_subsub.append(energy)
                print(
                    f"{seqlen}: {archname:<20} dtype_a={dtype_a:<10} dtype_w={dtype_w:<10}: {results_subsub[0]:.1e} (lit) {results_subsub[1]:.1e} (A100 est) {results_subsub[2]:.1e} (H100 est)"
                )

                results_sub[f"{dtype_a},{dtype_w}"] = results_subsub
            results[archname] = results_sub

            if save:
                with open(f"cost_estimate/energy_{seqlen}.json", "w") as file:
                    json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
