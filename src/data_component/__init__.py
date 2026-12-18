"""Corpus, dataset, and index tooling for retrieval research.

Provides the canonical on-disk dataset layout and the readers around it,
imported across the repo (the files of this folder, and ``annotation/``):

    layout.py           canonical paths, split-id + corpus-name rules (the data
                        root itself: ``utils.paths``)
    dataset_loaders.py  read queries / qrels / answers / nuggets from that layout
    doc_lookup.py       fetch corpus documents by id or row (byte-offset index)
    llm.py              an LLM that answers with a JSON object, the reply-failure
                        cap, the API key check: the dataset build's LLM calls and
                        the belief model's gold belief writer
    annotation/         the rows of the training datasets, the fact annotations
                        (also trqa_test's), name matching and TRQA's file
                        readers: written by the builds, read by the belief model

and one subpackage per job (a job imports the files above, never another
job; import a name from its module, nothing is re-exported here):

    download/             fetch TRQA / BrowseComp-Plus / NeuCLIR / RAGTIME into the canonical layout
    trqa_test/            build trqa_test (queries, qrels, annotations) from TRQA's release (trqa_raw)
    indexing/             build BM25 / SPLADE / dense indexes over a corpus (configs in
                          experiments/configs/index_build*.yaml)
    training_datasets/    build the training datasets and their gold annotation
                          (stages data_prepare and data_relevance of
                          experiments/training/create_training_data.py)
    training_runs/        the frozen agents' runs on the training datasets (stage
                          generate) and their episodes, read by the training pipelines

Canonical layout::

    {data_path}/queries/queries_{split}.jsonl
    {data_path}/qrels/qrels_{split}.txt
    {data_path}/nuggets/nuggets_{split}.jsonl
    {data_path}/corpus/{name}.jsonl
"""
