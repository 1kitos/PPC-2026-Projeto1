
package benchmark.execution;

import java.util.List;
import benchmark.workload.Workload;

public class SequentialStrategy implements ExecutionStrategy {

    @Override
    public <T, R> List<R> execute(List<T> items,Workload<T, R> workload) {
        return items.stream().map(workload::process).toList();
    }

    @Override
    public String getName() {
        return "Sequential";
    }
}
