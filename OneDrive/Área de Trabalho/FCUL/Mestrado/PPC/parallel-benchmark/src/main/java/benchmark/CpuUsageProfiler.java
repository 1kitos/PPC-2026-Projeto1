package benchmark;

import com.sun.management.OperatingSystemMXBean;
import org.openjdk.jmh.infra.BenchmarkParams;
import org.openjdk.jmh.infra.IterationParams;
import org.openjdk.jmh.profile.InternalProfiler;
import org.openjdk.jmh.results.AggregationPolicy;
import org.openjdk.jmh.results.IterationResult;
import org.openjdk.jmh.results.Result;
import org.openjdk.jmh.results.ScalarResult;

import java.lang.management.ManagementFactory;
import java.util.Collection;
import java.util.Collections;
import java.util.List;

public class CpuUsageProfiler implements InternalProfiler {

    private final OperatingSystemMXBean osBean;
    private final int availableProcessors;

    private long startCpuTimeNs;
    private long startWallTimeNs;

    public CpuUsageProfiler() {
        this.osBean = (OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();
        this.availableProcessors = osBean.getAvailableProcessors();
    }

    @Override
    public String getDescription() {
        return "Mede a percentagem media de utilizacao de CPU do processo JVM (%)";
    }

    @Override
    public void beforeIteration(BenchmarkParams benchmarkParams, IterationParams iterationParams) {
        this.startCpuTimeNs = osBean.getProcessCpuTime();
        this.startWallTimeNs = System.nanoTime();
    }

    @Override
    public Collection<? extends Result> afterIteration(
            BenchmarkParams benchmarkParams,
            IterationParams iterationParams,
            IterationResult result) {

        long endCpuTimeNs = osBean.getProcessCpuTime();
        long endWallTimeNs = System.nanoTime();

        long cpuDeltaNs = endCpuTimeNs - startCpuTimeNs;
        long wallDeltaNs = endWallTimeNs - startWallTimeNs;

        if (wallDeltaNs <= 0 || cpuDeltaNs < 0) {
            return Collections.emptyList();
        }

        double cpuUtilizationPct = ((double) cpuDeltaNs / ((double) wallDeltaNs * availableProcessors)) * 100.0;
        cpuUtilizationPct = Math.min(100.0, Math.max(0.0, cpuUtilizationPct));

        return List.of(
                new ScalarResult(
                        "cpu.utilization.pct",
                        cpuUtilizationPct,
                        "%",
                        AggregationPolicy.AVG
                )
        );
    }
}