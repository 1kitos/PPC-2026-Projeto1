package benchmark;

import benchmark.config.BenchmarkConfig;

public class ConfigTest {

    public static void main(String[] args) {

        BenchmarkConfig config =
                BenchmarkConfig.load("config/benchmark.yaml");

        BenchmarkConfig.Benchmark benchmark = config.getBenchmark();

        System.out.println("Java versions: " + benchmark.getJavaVersions());
        System.out.println("Item counts: " + benchmark.getItemCounts());
        System.out.println("Workloads: " + benchmark.getWorkloads());
        System.out.println("Strategies: " + benchmark.getStrategies());
        System.out.println("Warmup: " + benchmark.getWarmupIterations());
        System.out.println("Measurements: " + benchmark.getMeasurementIterations());
        System.out.println("Forks: " + benchmark.getForks());
    }
}
