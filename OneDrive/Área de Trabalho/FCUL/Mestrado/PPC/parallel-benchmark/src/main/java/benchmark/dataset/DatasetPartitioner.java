package benchmark.dataset;

import java.util.ArrayList;
import java.util.List;

public class DatasetPartitioner {

    public List<String> partition(
            List<String> dataset,
            int numberOfItems
    ) {
        if (numberOfItems <= 0 || numberOfItems > dataset.size()) {
            throw new IllegalArgumentException("Invalid number of items");
        }

        return new ArrayList<>(dataset.subList(0, numberOfItems));
    }
}
