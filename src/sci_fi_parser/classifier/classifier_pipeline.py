from sci_fi_parser.classifier.image_classifier import ImageClassifier
from sci_fi_parser.schema import ImageSet

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif")


def start_classification(image_set: ImageSet, classifier: ImageClassifier) -> None:
    """
    Iterates over the image set, classifies each image and adds the result.

    """
    image_paths = [(im_id, image_set.get_image_path(im_id)) for im_id in image_set]
    for im_id, im_path in image_paths:
        if im_path.suffix.lower() in IMAGE_SUFFIXES:
            classification, scores = classifier.classify_image(im_path)
            image_set.add_classification_result(im_id, classification)
            image_set.add_classification_raw(im_id, scores)
