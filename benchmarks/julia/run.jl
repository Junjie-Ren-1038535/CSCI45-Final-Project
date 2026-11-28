
using JSON
using Printf
using LinearAlgebra

include("operations.jl")
include("benchmark_runner.jl")


function get_argument(name, default)

    index = findfirst(==(name), ARGS)

    if isnothing(index)
        return default
    end

    if index == length(ARGS)
        error("Missing value for $name")
    end

    return ARGS[index + 1]
end


function main()

    sizes = parse.(
        Int,
        split(
            get_argument(
                "--sizes",
                "256,512,1024,2048"
            ),
            ","
        )
    )

    thread_counts = parse.(
        Int,
        split(
            get_argument("--threads", "1,2,4,8"),
            ","
        )
    )

    dtypes = split(
        get_argument(
            "--dtypes",
            "float32,float64"
        ),
        ","
    )

    warmup = parse(
        Int,
        get_argument("--warmup", "5")
    )

    iterations = parse(
        Int,
        get_argument("--iterations", "20")
    )

    output = get_argument(
        "--output",
        "results/cross_language/julia.json"
    )

    results = []

    for threads in thread_counts

        BLAS.set_num_threads(threads)

        if BLAS.get_num_threads() != threads
            error("BLAS thread allocation mismatch")
        end

        println("Verified BLAS threads: ", threads)

        for dtype in dtypes

            T = if dtype == "float32"
                Float32
            elseif dtype == "float64"
                Float64
            else
                error("Unsupported dtype: $dtype")
            end

            for size in sizes

                a, b, bias = create_inputs(size, T)

                operations = build_operations(
                    a, b, bias
                )

                for (name, operation) in operations

                    result = run_benchmark(
                        name,
                        operation,
                        size,
                        dtype,
                        threads;
                        warmup=warmup,
                        iterations=iterations
                    )

                    push!(results, result)

                    @printf(
                        "%-10s | size=%4d | %s | threads=%d | median=%.4f ms\n",
                        name,
                        size,
                        dtype,
                        threads,
                        result["median_ms"]
                    )

                    flush(stdout)
                end
            end
        end
    end

    report = Dict(
        "environment" => benchmark_environment(),
        "configuration" => Dict(
            "sizes" => sizes,
            "threads" => thread_counts,
            "dtypes" => dtypes,
            "warmup" => warmup,
            "iterations" => iterations
        ),
        "results" => results
    )

    mkpath(dirname(output))

    open(output, "w") do file
        JSON.print(file, report, 2)
        println(file)
    end

    println("\nResults saved: ", output)
end


main()
