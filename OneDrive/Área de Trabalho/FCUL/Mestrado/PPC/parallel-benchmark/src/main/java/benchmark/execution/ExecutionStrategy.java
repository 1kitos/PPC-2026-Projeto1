package benchmark.execution;

import java.util.List;
import benchmark.workload.Workload;

public interface ExecutionStrategy {

    <T, R> List<R> execute(List<T> items,Workload<T, R> workload);

    String getName();
}
