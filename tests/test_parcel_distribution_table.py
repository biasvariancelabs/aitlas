from types import SimpleNamespace

import pandas as pd
import pytest

from aitlas.datasets.breizhcrops import BreizhCropsDataset
from aitlas.datasets.crops_classification import CropsDataset


@pytest.mark.parametrize("dataset_class", [CropsDataset, BreizhCropsDataset])
def test_parcel_distribution_table_adds_total_row(dataset_class):
    # parcel_distribution_table only reads the index and the processing level, so a stand-in
    # object is enough and no crop data has to be downloaded
    index = pd.DataFrame({"id": range(7), "region": ["frh01"] * 3 + ["frh02"] * 4})
    dataset = SimpleNamespace(index=index, config=SimpleNamespace(level="L1C"))

    table = dataset_class.parcel_distribution_table(dataset)

    assert list(table.columns) == ["Region NUTS-3", "# L1C"]
    assert list(table["Region NUTS-3"]) == ["frh01", "frh02", "Total"]
    assert list(table["# L1C"]) == [3, 4, 7]
    assert pd.api.types.is_integer_dtype(table["# L1C"])
