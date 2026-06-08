#!/usr/bin/env python3
"""
Example script demonstrating how to use the HitSearchMLAlgorithm.

This script shows how to:
1. Set up a sequencer
2. Configure the HitSearchMLAlgorithm
3. Run the algorithm with ONNX models

Usage:
    python hit_search_ml_example.py <detector_classifier.onnx> <hit_predictor.onnx> [options]
"""

import argparse
import sys
from pathlib import Path

import acts
import acts.examples
from acts.examples.odd import getOpenDataDetector


def runHitSearchML(
    detectorClassifierPath: Path,
    hitPredictorPath: Path,
    inputSeeds: str = "seeds",
    outputTracks: str = "tracks_ml",
    minHits: int = 6,
    uncertainty: float = 10.0,
    events: int = 10,
    logLevel=acts.logging.INFO,
):
    """
    Run the ML Hit Search algorithm.

    Parameters:
    -----------
    detectorClassifierPath : Path
        Path to the detector classifier ONNX model
    hitPredictorPath : Path
        Path to the hit predictor ONNX model
    inputSeeds : str
        Name of the input seed collection
    outputTracks : str
        Name of the output track collection
    minHits : int
        Minimum number of hits required for a track
    uncertainty : float
        Uncertainty window for hit search in mm
    events : int
        Number of events to process
    logLevel : acts.logging.Level
        Logging level
    """
    # Create sequencer
    s = acts.examples.Sequencer(
        events=events,
        numThreads=1,
        logLevel=logLevel,
    )

    print("=== ML Hit Search Algorithm Example ===")
    print(f"Detector Classifier Model: {detectorClassifierPath}")
    print(f"Hit Predictor Model: {hitPredictorPath}")
    print(f"Input Seeds: {inputSeeds}")
    print(f"Output Tracks: {outputTracks}")
    print(f"Min Hits: {minHits}")
    print(f"Uncertainty Window: {uncertainty} mm")
    print(f"Number of Events: {events}")
    print()

    # Configure the HitSearchMLAlgorithm
    hitSearchCfg = acts.examples.HitSearchMLAlgorithm.Config(
        inputSeeds=inputSeeds,
        NNDetectorClassifier=str(detectorClassifierPath),
        NNHitPredictor=str(hitPredictorPath),
        outputTracks=outputTracks,
        minHit=minHits,
        uncertainty=uncertainty,
    )

    # Create and add the algorithm
    hitSearchAlg = acts.examples.HitSearchMLAlgorithm(
        hitSearchCfg,
        level=logLevel,
    )
    s.addAlgorithm(hitSearchAlg)

    print("Starting event processing...")

    # Run the sequencer
    s.run()

    print(f"Successfully processed {events} events.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ML Hit Search Algorithm example"
    )
    parser.add_argument(
        "detector_classifier",
        type=Path,
        help="Path to detector classifier ONNX model",
    )
    parser.add_argument(
        "hit_predictor",
        type=Path,
        help="Path to hit predictor ONNX model",
    )
    parser.add_argument(
        "--input-seeds",
        type=str,
        default="seeds",
        help="Input seed collection name (default: seeds)",
    )
    parser.add_argument(
        "--output-tracks",
        type=str,
        default="tracks_ml",
        help="Output track collection name (default: tracks_ml)",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=6,
        help="Minimum hits per track (default: 6)",
    )
    parser.add_argument(
        "--uncertainty",
        type=float,
        default=10.0,
        help="Search uncertainty window in mm (default: 10.0)",
    )
    parser.add_argument(
        "--events",
        type=int,
        default=10,
        help="Number of events to process (default: 10)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["VERBOSE", "DEBUG", "INFO", "WARNING", "ERROR", "FATAL"],
        help="Logging level (default: INFO)",
    )

    args = parser.parse_args()

    # Validate model files exist
    if not args.detector_classifier.exists():
        print(f"Error: Detector classifier model not found: {args.detector_classifier}")
        sys.exit(1)

    if not args.hit_predictor.exists():
        print(f"Error: Hit predictor model not found: {args.hit_predictor}")
        sys.exit(1)

    # Convert log level string to acts.logging.Level
    logLevelMap = {
        "VERBOSE": acts.logging.VERBOSE,
        "DEBUG": acts.logging.DEBUG,
        "INFO": acts.logging.INFO,
        "WARNING": acts.logging.WARNING,
        "ERROR": acts.logging.ERROR,
        "FATAL": acts.logging.FATAL,
    }
    logLevel = logLevelMap[args.log_level]

    # Run the example
    runHitSearchML(
        detectorClassifierPath=args.detector_classifier,
        hitPredictorPath=args.hit_predictor,
        inputSeeds=args.input_seeds,
        outputTracks=args.output_tracks,
        minHits=args.min_hits,
        uncertainty=args.uncertainty,
        events=args.events,
        logLevel=logLevel,
    )
