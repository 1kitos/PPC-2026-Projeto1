package benchmark;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.TimeUnit;

import org.openjdk.jmh.annotations.*;

import benchmark.dataset.DatasetLoader;
import benchmark.execution.*;
import benchmark.workload.*;

@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(3)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@State(Scope.Thread)
public class BenchmarkRunner {

	// ALTERA ESTE CAMINHO PARA O TEU FICHEIRO REAL DO GH ARCHIVE:
	private static final String DATASET_PATH = "data/gharchive.json";
	private static final String DISK_POOL_DIR = "data/disk_pool";

	@Param({ "10", "50", "100", "250", "500", "1000", "5000" })
	public int numberOfItems;

	@Param({ "SMALL", "MEDIUM", "LARGE" })
	public String payloadClass;

	@Param({ "HASHING", "JSON", "TEXT", "DISK_HASHING" })
	public String workloadType;

	@Param({ "SEQUENTIAL", "PARALLEL", "VIRTUAL" })
	public String strategyType;

	private List<String> items;
	private ExecutionStrategy strategy;
	private Workload<String, ?> workload;

	@Setup(Level.Trial)
	public void setup() throws IOException {
		DatasetLoader loader = new DatasetLoader();
		Path datasetFile = Path.of(DATASET_PATH);

		if ("DISK_HASHING".equals(workloadType)) {
			// Para disco, payloadClass não varia o ficheiro; evita repetir o mesmo teste 3x
			if (!"SMALL".equals(payloadClass)) {
				items = List.of();
				return;
			}
			items = loader.prepareDiskFiles(datasetFile, Path.of(DISK_POOL_DIR), numberOfItems);
		} else {
			items = loader.loadBySizeClass(datasetFile, payloadClass, numberOfItems);
		}

		strategy = switch (strategyType) {
		case "SEQUENTIAL" -> new SequentialStrategy();
		case "PARALLEL" -> new ParallelStreamStrategy();
		case "VIRTUAL" -> new VirtualThreadStrategy();
		default -> throw new IllegalArgumentException("Unknown strategy");
		};

		workload = switch (workloadType) {
		case "HASHING" -> new HashingTask();
		case "JSON" -> new JsonParsingTask();
		case "TEXT" -> new TextProcessingTask();
		case "DISK_HASHING" -> new DiskHashingTask();
		default -> throw new IllegalArgumentException("Unknown workload");
		};
	}

	@Benchmark
	public Object executeBenchmark() {
		if (items.isEmpty()) {
			return null;
		}
		return strategy.execute(items, workload);
	}
}