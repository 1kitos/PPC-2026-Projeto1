package benchmark.workload;

@FunctionalInterface
public interface Workload<T, R> {

    R process(T item);

}
