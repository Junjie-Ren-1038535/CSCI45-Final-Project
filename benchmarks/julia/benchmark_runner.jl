
using Statistics
using LinearAlgebra
using Sockets


function run_benchmark(
    name,
    operation,
    size,
    dtype,
    threads;
    warmup=5,
    iterations=20
)

    if warmup < 0 || iterations < 2
        error("Invalid iteration counts")
    end

    start = time_ns()

    output = operation()

    first_call_ms = (time_ns() - start) / 1e6

    for _ in 1:warmup
        output = operation()
    end

    GC.gc()

    samples = Float64[]

    for _ in 1:iterations

        start = time_ns()

        output = operation()

        elapsed = (time_ns() - start) / 1e6

        push!(samples, elapsed)
    end

    checksum = output isa Number ?
        Float64(output) :
        sum(Float64, output)

    if !isfinite(checksum)
        error("Non-finite result: $name")
    end

    return Dict(
        "language" => "julia",
        "operation" => name,
        "size" => size,
        "dtype" => dtype,
        "threads" => threads,
        "warmup_iterations" => warmup,
        "iterations" => iterations,
        "first_call_ms" => first_call_ms,
        "mean_ms" => mean(samples),
        "median_ms" => median(samples),
        "min_ms" => minimum(samples),
        "max_ms" => maximum(samples),
        "std_ms" => std(samples),
        "checksum" => checksum,
        "samples_ms" => samples
    )
end


function benchmark_environment()

    return Dict(
        "hostname" => gethostname(),
        "julia_version" => string(VERSION),
        "architecture" => string(Sys.ARCH),
        "cpu_threads" => Sys.CPU_THREADS,
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "blas_config" => string(BLAS.get_config())
    )
end
