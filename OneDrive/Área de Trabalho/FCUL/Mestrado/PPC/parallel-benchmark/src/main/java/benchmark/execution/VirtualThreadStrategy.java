package benchmark.execution;

import java.util.List;
import java.util.concurrent.Executors;
import benchmark.workload.Workload;

public class VirtualThreadStrategy implements ExecutionStrategy {

    @Override
    public <T, R> List<R> execute(List<T> items,Workload<T, R> workload) {
        try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {

            var futures = items.stream().map(item -> executor.submit(() -> workload.process(item))).toList();

            return futures.stream().map(future -> {
                        							try {
                        									return future.get();
                        								} catch (Exception e) {
                        									throw new RuntimeException(e);
                        								}
                    								}).toList();
        }
    }

    @Override
    public String getName() {
        return "VirtualThreads";
    }
}
