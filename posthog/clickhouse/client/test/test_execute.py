import pytest
from unittest.mock import MagicMock, patch

from posthog.clickhouse.client.connection import ClickHouseUser, Workload
from posthog.clickhouse.client.execute import sync_execute
from posthog.clickhouse.query_tagging import Product, tags_context


@pytest.fixture
def client_from_pool():
    with patch("posthog.clickhouse.client.execute.get_client_from_pool") as mock:
        client = MagicMock()
        client.execute.return_value = [(1,)]
        mock.return_value.__enter__.return_value = client
        yield mock


@pytest.mark.parametrize(
    "workload,expected_workload",
    [
        (Workload.DEFAULT, Workload.ONLINE),
        (Workload.OFFLINE, Workload.ONLINE),
        (Workload.LOGS, Workload.LOGS),
    ],
)
def test_process_query_task_workload_routing(client_from_pool, workload, expected_workload):
    # The async query worker forces queries onto the online cluster, but must not override
    # cluster-pinned workloads: LOGS-workload tables only exist on the logs cluster.
    with tags_context(kind="celery", id="posthog.tasks.tasks.process_query_task"):
        sync_execute("SELECT 1", workload=workload, flush=False)

    called_workload, _, _, called_ch_user = client_from_pool.call_args[0]
    assert called_workload == expected_workload
    assert called_ch_user == ClickHouseUser.APP


@pytest.mark.parametrize(
    "workload,expected_workload",
    [
        (Workload.DEFAULT, Workload.ENDPOINTS),
        (Workload.LOGS, Workload.LOGS),
    ],
)
def test_endpoints_tag_workload_routing(client_from_pool, workload, expected_workload):
    # The ENDPOINTS tag reroutes queries to the endpoints cluster, but must not override
    # the LOGS cluster pin either.
    with tags_context(kind="request", id="api/endpoint", workload=Workload.ENDPOINTS):
        sync_execute("SELECT 1", workload=workload, flush=False)

    assert client_from_pool.call_args[0][0] == expected_workload


@pytest.mark.parametrize(
    "product,kind,tag_id,expected_ch_user",
    [
        # Background AI observability fan-out needs its own budget. Sharing DEFAULT's server-side
        # concurrency cap is what exhausted it, stalling trace summarization, clustering and eval
        # reports — and it fails silently, so nothing else would catch a regression here.
        (Product.LLM_ANALYTICS, "temporal", "llma-eval-reports", ClickHouseUser.LLM_ANALYTICS),
        # The interactive AI observability API carries the same product tag but belongs on APP.
        # Putting request latency behind a batch budget would be the same starvation in reverse.
        (Product.LLM_ANALYTICS, "request", "api/projects/2/llm_analytics", ClickHouseUser.APP),
        # Routing keys on the product, not on merely running inside Temporal.
        (Product.WAREHOUSE, "temporal", "data-imports", ClickHouseUser.DEFAULT),
    ],
)
def test_llm_analytics_ch_user_routing(client_from_pool, product, kind, tag_id, expected_ch_user):
    with tags_context(product=product, kind=kind, id=tag_id):
        sync_execute("SELECT 1", flush=False)

    assert client_from_pool.call_args[0][3] == expected_ch_user


@pytest.mark.parametrize("exempt_ch_user", [ClickHouseUser.HOGQL, ClickHouseUser.META])
def test_metadata_queries_keep_their_user_inside_a_product(client_from_pool, exempt_ch_user):
    # Schema introspection runs during HogQL compilation, so it rides along with every product
    # query. Letting the product override capture it would spend a constrained product budget on
    # cheap metadata and starve the queries that budget exists for.
    with tags_context(product=Product.LLM_ANALYTICS, kind="temporal", id="llma-eval-reports"):
        sync_execute("SELECT 1", flush=False, ch_user=exempt_ch_user)

    assert client_from_pool.call_args[0][3] == exempt_ch_user
