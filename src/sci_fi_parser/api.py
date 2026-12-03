"""Public parsing API for running the Sci-Fi-Parser pipeline.

This module exposes a convenience function for parsing a folder of PDFs and a
result object for accessing the parsed image and PDF sets, saving outputs, and
loading benchmark-friendly data frames.
"""

from importlib.resources import files
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from sci_fi_parser.cache import add_to_cache, in_cache, init_cache
from sci_fi_parser.classifier.classifier_pipeline import start_classification
from sci_fi_parser.classifier.image_classifier import DoclingClassifier
from sci_fi_parser.image_extraction.extraction_pipeline import start_extraction
from sci_fi_parser.object_detection.detection_pipeline import start_ocr
from sci_fi_parser.object_detection.ocr import Ocr
from sci_fi_parser.schema import ImageSet, PdfSet
from sci_fi_parser.storage.writer import save_image_set, save_pdf_set
from sci_fi_parser.vlm.vlm import ChatCompletionsVLM
from sci_fi_parser.vlm.vlm_config import load_profile
from sci_fi_parser.vlm.vlm_pipeline import start_vlm

DEFAULT_EXTRACTED_IMAGE_DIR = Path.cwd() / "temp" / "extracted_images"
DEFAULT_VLM_CONFIG = files("sci_fi_parser.config").joinpath("vlm.toml")


class ParseResult:
    """Represents the result of one parsing run."""

    def __init__(
        self,
        image_set: ImageSet,
        pdf_set: PdfSet,
        output_dir: str | Path | None = None,
    ):
        self._image_set = image_set
        self._pdf_set = pdf_set
        self._output_dir = Path(output_dir) if output_dir else None

    @property
    def images(self) -> ImageSet:
        """Return the parsed images and associated metadata."""

        return self._image_set

    @property
    def pdfs(self) -> PdfSet:
        """Return the parsed PDFs and associated metadata."""

        return self._pdf_set

    @property
    def output_dir(self) -> Path | None:
        """Return the saved output directory, if one has been set."""

        return self._output_dir

    def summary(self) -> dict:
        """Return a compact summary of the parsed dataset.

        Returns:
            A dictionary containing PDF and image counts.
        """

        return {
            "pdf_count": len(self._pdf_set),
            "image_count": len(self._image_set),
        }

    def save(self, output_dir: str | Path) -> None:
        """Save the parsed dataset as JSONL and Parquet.

        Args:
            output_dir: Directory where the parsed dataset will be written.
        """

        output_dir = Path(output_dir)

        save_image_set(
            image_set=self._image_set,
            output_dir=output_dir,
        )

        self._output_dir = output_dir

    def _require_saved_output(self) -> Path:
        if self._output_dir is None:
            raise ValueError(
                "No output directory available. Pass output_dir to parse_folder() or call result.save(...)."
            )

        return self._output_dir

    def charts_dataframe(self) -> pd.DataFrame:
        """Load ``charts.parquet`` as a DataFrame.

        Returns:
            A DataFrame loaded from ``tables/charts.parquet``.
        """

        output_dir = self._require_saved_output()

        return pd.read_parquet(output_dir / "tables" / "charts.parquet")

    def series_dataframe(self) -> pd.DataFrame:
        """Load ``series.parquet`` as a DataFrame.

        Returns:
            A DataFrame loaded from ``tables/series.parquet``.
        """

        output_dir = self._require_saved_output()

        return pd.read_parquet(output_dir / "tables" / "series.parquet")

    def points_dataframe(self) -> pd.DataFrame:
        """Load ``points.parquet`` as a DataFrame.

        Returns:
            A DataFrame loaded from ``tables/points.parquet``.
        """

        output_dir = self._require_saved_output()

        return pd.read_parquet(output_dir / "tables" / "points.parquet")


def parse_folder(
    input_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    extracted_image_dir: str | Path = DEFAULT_EXTRACTED_IMAGE_DIR,
    vlm_config: str | Path = DEFAULT_VLM_CONFIG,
    review_vlm_config: str | Path | None = None,
    classify: bool = True,
    ocr: bool = True,
    vlm: bool = True,
    skip_confident_charts: bool = False,
    vlm_fallback_only: bool = False,
) -> ParseResult:
    """Parse all PDFs inside a folder.

    Args:
        input_dir: Folder containing PDF files.
        output_dir: If provided, save JSONL and Parquet outputs.
        extracted_image_dir: Temporary folder used during image extraction.
        vlm_config: Path to the VLM configuration file.
        review_vlm_config: Optional stronger VLM for charts whose axes are likely wrong.
        classify: Whether to run chart classification.
        ocr: Whether to run OCR.
        vlm: Whether to run VLM extraction.
        skip_confident_charts: Skip the VLM for charts whose CV result says it is
            confident enough to need no LLM.
        vlm_fallback_only: Call the VLM only for charts CV failed to read (nothing
            read, or a line chart with at most four points per series); every other
            chart keeps its CV result.

    Returns:
        A parse result containing the populated image and PDF sets.

    """

    input_pdfs = Path(input_dir).iterdir()

    if classify:
        classifier_instance = DoclingClassifier()

    if ocr:
        ocr_instance = Ocr()

    if vlm:
        profile = load_profile(Path(vlm_config))
        vlm_instance = ChatCompletionsVLM(profile)
        review_vlm_instance = (
            ChatCompletionsVLM(load_profile(Path(review_vlm_config))) if review_vlm_config else None
        )

    image_set = (
        ImageSet.from_jsonl(Path(output_dir) / "raw" / "image_set.jsonl") if output_dir else ImageSet()
    )
    pdf_set = PdfSet.from_jsonl(Path(output_dir) / "raw" / "pdf_set.jsonl") if output_dir else PdfSet()

    with init_cache(output_dir) as cache:
        for pdf in tqdm(input_pdfs):
            if in_cache(pdf, cache):
                continue

            single_image_set = ImageSet()
            single_pdf_set = PdfSet()

            start_extraction(
                pdf,
                single_image_set,
                single_pdf_set,
                Path(extracted_image_dir),
            )

            if classify:
                start_classification(single_image_set, classifier_instance)

            if ocr:
                start_ocr(single_image_set, ocr_instance)

            if vlm:
                start_vlm(
                    single_image_set,
                    vlm_instance,
                    review_vlm_instance,
                    skip_confident_charts,
                    vlm_fallback_only,
                )

            if output_dir is not None:
                save_image_set(
                    image_set=single_image_set,
                    output_dir=Path(output_dir),
                )

                save_pdf_set(pdf_set=single_pdf_set, output_dir=Path(output_dir))

            image_set.extend(single_image_set)
            pdf_set.extend(single_pdf_set)

            add_to_cache(pdf, cache)

    return ParseResult(
        image_set=image_set,
        pdf_set=pdf_set,
        output_dir=output_dir,
    )
