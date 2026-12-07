# DataGEMS Dataset Recommendation Service

The **Dataset-to-Dataset Recommendation Service** (Task T4.3, led by ARC) identifies and ranks relevant datasets given a query dataset, reducing manual effort in dataset discovery across the DataGEMS platform. Given query dataset metadata—such as title, description, and thematic domain—the engine produces a ranked list of related datasets displayed in the DataGEMS platform and available for consumption by other services.

## Role in DataGEMS and Use Cases

Beyond general dataset discovery across the DataGEMS platform, recommendation services are instantiated and demonstrated across DataGEMS use cases (higher education, lifelong learning, language, and weather), adapting inputs, retrieval strategies, and recommendation targets to each domain:

* **Higher Education (MathE — UC1T2):** Student-level adaptive quiz recommendation, recommending multiple-choice questions (MCQs) adapted to a student's performance history and target subtopics using MathE educational materials (PDFs and OCR-extracted text)
* **Dataset Profiles & Benchmarks:** Uses platform dataset profiles (`data/gems_datasets_metadata/`, containing title, description, thematic domain, publisher/source, and license) as well as utilities for the DataFinder benchmark (`data/datafinder/`) and MathE (`data/mathe/`)

## Documentation

* [Configuration & Deployment](configuration_deployment.md)
* [API Reference](api.md)
* [Architecture](architecture.md)

## Contact

For any questions, you can consult the FAQ, check if there is a relevant [issue](https://github.com/datagems-eosc/dataset-recsys/issues) answering your question or contact the [DataGEMS Help Desk](https://datagems.eu/contact-us/).
