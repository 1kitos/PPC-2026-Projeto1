
package benchmark.config;

import java.io.InputStream;
import java.util.List;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.dataformat.yaml.YAMLFactory;

public class BenchmarkConfig {

	private Benchmark benchmark;

	public Benchmark getBenchmark() {
		return benchmark;
	}

	public void setBenchmark(Benchmark benchmark) {
		this.benchmark = benchmark;
	}

	public static BenchmarkConfig load(String path) {
		ObjectMapper mapper = new ObjectMapper(new YAMLFactory());

		try (InputStream input = BenchmarkConfig.class.getClassLoader().getResourceAsStream(path)) {

			if (input == null) {
				throw new IllegalArgumentException("Configuration file not found: " + path);
			}

			return mapper.readValue(input, BenchmarkConfig.class);

		} catch (Exception e) {
			throw new RuntimeException("Failed to load benchmark configuration", e);
		}
	}

	public static class Benchmark {

		private List<Integer> javaVersions;
		private List<Integer> itemCounts;
		private List<String> workloads;
		private List<String> strategies;
		private int warmupIterations;
		private int measurementIterations;
		private int forks;

		public List<Integer> getJavaVersions() {
			return javaVersions;
		}

		public void setJavaVersions(List<Integer> value) {
			this.javaVersions = value;
		}

		public List<Integer> getItemCounts() {
			return itemCounts;
		}

		public void setItemCounts(List<Integer> value) {
			this.itemCounts = value;
		}

		public List<String> getWorkloads() {
			return workloads;
		}

		public void setWorkloads(List<String> value) {
			this.workloads = value;
		}

		public List<String> getStrategies() {
			return strategies;
		}

		public void setStrategies(List<String> value) {
			this.strategies = value;
		}

		public int getWarmupIterations() {
			return warmupIterations;
		}

		public void setWarmupIterations(int value) {
			this.warmupIterations = value;
		}

		public int getMeasurementIterations() {
			return measurementIterations;
		}

		public void setMeasurementIterations(int value) {
			this.measurementIterations = value;
		}

		public int getForks() {
			return forks;
		}

		public void setForks(int value) {
			this.forks = value;
		}
	}
}
