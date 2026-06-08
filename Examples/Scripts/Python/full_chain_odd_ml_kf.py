#!/usr/bin/env python3
"""
Full chain with the OpenDataDetector using ML-based hit search
followed by Kalman Filter track fitting.

This extends full_chain_odd_ml.py by adding a KF fitting step after the
ML track finding, which produces fitted track parameters (d0, z0, phi,
theta, q/p) with covariance, chi2/ndf, and enables parameter resolution
evaluation.

Pipeline:
  1.  Particle gun simulation (single muons)
  2.  Fatras simulation
  3.  Digitization
  4.  Particle selection
  5.  Seeding (standard) -> seeds + estimatedparameters
  6.  SpacePointMaker (all layers)
  7.  ML Hit Search -> prototracks_ml + estimatedparameters_ml
  8.  Kalman Filter fitting -> kf_tracks
  9.  Track-truth matching
  10. Performance writers (finding efficiency + fitting residuals)
"""

import argparse
import pathlib

import acts
import acts.examples
from acts.examples.simulation import (
    MomentumConfig,
    EtaConfig,
    PhiConfig,
    ParticleConfig,
    ParticleSelectorConfig,
    addParticleGun,
    addFatras,
    addDigitization,
    addDigiParticleSelection,
)
from acts.examples.reconstruction import addSeeding
from acts.examples.odd import getOpenDataDetector, getOpenDataDetectorDirectory

u = acts.UnitConstants

parser = argparse.ArgumentParser(
    description="Full chain with ODD using ML hit search + Kalman Filter"
)
parser.add_argument(
    "--output", "-o",
    help="Output directory",
    type=pathlib.Path,
    default=pathlib.Path.cwd() / "odd_ml_kf_output",
)
parser.add_argument("--events", "-n", help="Number of events", type=int, default=10)
parser.add_argument(
    "--onnx-model",
    help="Path to the hit-predictor ONNX model",
    type=str,
    required=True,
)
parser.add_argument("--window-size", help="ML window size", type=int, default=4)
parser.add_argument("--min-hits", help="Min hits per track", type=int, default=6)
parser.add_argument("--max-extensions", help="Max extension steps", type=int, default=20)
parser.add_argument(
    "--uncertainty", help="Nearest-neighbor search radius (mm)", type=float, default=10.0
)
parser.add_argument("--norm-x", help="X normalization", type=float, default=1050.0)
parser.add_argument("--norm-y", help="Y normalization", type=float, default=1050.0)
parser.add_argument("--norm-z", help="Z normalization", type=float, default=3050.0)
parser.add_argument(
    "--max-r",
    type=float,
    default=1100.0,
    help="Maximum transverse radius (mm) before stopping ML extension",
)
parser.add_argument(
    "--outward-radius-fraction",
    type=float,
    default=0.95,
    help="Stop extension if predR <= lastR * this (default 0.95). Try 0.85 for barrel–endcap",
)
parser.add_argument(
    "--uncertainty-eta-cap",
    type=float,
    default=6.0,
    help="Cap eta-scaled uncertainty at this times uncBase (default 6). Try 3 to tighten endcaps",
)
parser.add_argument(
    "--gun-particles", help="Particles per vertex", type=int, default=4
)
parser.add_argument(
    "--gun-multiplicity", help="Number of vertices", type=int, default=200
)
parser.add_argument(
    "--gun-eta-range", nargs=2, type=float, default=[-3.0, 3.0],
    help="Eta range of particle gun",
)
parser.add_argument(
    "--gun-pt-range", nargs=2, type=float, default=[1.0, 10.0],
    help="Pt range in GeV",
)

args = parser.parse_args()
outputDir = args.output
outputDir.mkdir(parents=True, exist_ok=True)

geoDir = getOpenDataDetectorDirectory()
actsDir = pathlib.Path(__file__).parent.parent.parent.parent

oddMaterialMap = geoDir / "data/odd-material-maps.root"
oddDigiConfig = actsDir / "Examples/Configs/odd-digi-smearing-config.json"
oddSeedingSel = actsDir / "Examples/Configs/odd-seeding-config.json"
oddMaterialDeco = acts.IMaterialDecorator.fromFile(oddMaterialMap)

detector = getOpenDataDetector(odd_dir=geoDir, materialDecorator=oddMaterialDeco)
trackingGeometry = detector.trackingGeometry()
field = acts.ConstantBField(acts.Vector3(0.0, 0.0, 2.0 * u.T))
rnd = acts.examples.RandomNumbers(seed=42)

s = acts.examples.Sequencer(
    events=args.events,
    numThreads=1,
    outputDir=str(outputDir),
)

# ===== 1. Particle Gun =====
addParticleGun(
    s,
    MomentumConfig(
        args.gun_pt_range[0] * u.GeV,
        args.gun_pt_range[1] * u.GeV,
        transverse=True,
    ),
    EtaConfig(args.gun_eta_range[0], args.gun_eta_range[1]),
    PhiConfig(0.0, 360.0 * u.degree),
    ParticleConfig(args.gun_particles, acts.PdgParticle.eMuon, randomizeCharge=True),
    vtxGen=acts.examples.GaussianVertexGenerator(
        mean=acts.Vector4(0, 0, 0, 0),
        stddev=acts.Vector4(0.0125 * u.mm, 0.0125 * u.mm, 55.5 * u.mm, 1.0 * u.ns),
    ),
    multiplicity=args.gun_multiplicity,
    rnd=rnd,
)

# ===== 2. Fatras Simulation =====
addFatras(
    s,
    trackingGeometry,
    field,
    enableInteractions=True,
    rnd=rnd,
)

# ===== 3. Digitization =====
addDigitization(
    s,
    trackingGeometry,
    field,
    digiConfigFile=oddDigiConfig,
    rnd=rnd,
)

# ===== 4. Particle Selection =====
addDigiParticleSelection(
    s,
    ParticleSelectorConfig(
        pt=(1.0 * u.GeV, None),
        eta=(-3.0, 3.0),
        measurements=(9, None),
        removeNeutral=True,
    ),
)

# ===== 5. Seeding =====
# This produces "seeds", "estimatedparameters", "spacepoints", "prototracks"
addSeeding(
    s,
    trackingGeometry,
    field,
    initialSigmas=[
        1 * u.mm, 1 * u.mm, 1 * u.degree, 1 * u.degree,
        0 * u.e / u.GeV, 1 * u.ns,
    ],
    initialSigmaQoverPt=0.1 * u.e / u.GeV,
    initialSigmaPtRel=0.1,
    initialVarInflation=[1.0] * 6,
    particleHypothesis=acts.ParticleHypothesis.muon,
    geoSelectionConfigFile=oddSeedingSel,
    logLevel=acts.logging.INFO,
)

# ===== 6. Make additional space points from ALL layers for ML hit search =====
# Pixel + short-strip layers have 2D measurements → pixel-style space points
pixelSStripConfig = actsDir / "Examples/Configs/odd-pixel-shortstrip-layers-config.json"
pixelSStripSel = acts.examples.json.readJsonGeometryList(str(pixelSStripConfig))

# Long-strip layers have 1D measurements → need stereo-pair space points
stripConfig = actsDir / "Examples/Configs/odd-strip-spacepoint-selection.json"
stripSel = acts.examples.json.readJsonGeometryList(str(stripConfig))

spMakerAll = acts.examples.SpacePointMaker(
    level=acts.logging.INFO,
    inputMeasurements="measurements",
    outputSpacePoints="spacepoints_all",
    trackingGeometry=trackingGeometry,
    geometrySelection=pixelSStripSel,
    stripGeometrySelection=stripSel,
)
s.addAlgorithm(spMakerAll)

# ===== 7. ML Hit Search =====
# Now also reads "estimatedparameters" and outputs aligned "estimatedparameters_ml"
from acts.examples.onnx import HitSearchMLAlgorithm

mlHitSearch = HitSearchMLAlgorithm(
    level=acts.logging.INFO,
    inputSeeds="seeds",
    inputSpacePoints=["spacepoints_all"],
    nnHitPredictor=str(args.onnx_model),
    inputInitialTrackParameters="estimatedparameters",
    outputProtoTracks="prototracks_ml",
    outputInitialTrackParameters="estimatedparameters_ml",
    windowSize=args.window_size,
    minHits=args.min_hits,
    maxExtensions=args.max_extensions,
    uncertainty=args.uncertainty,
    normX=args.norm_x,
    normY=args.norm_y,
    normZ=args.norm_z,
    maxR=args.max_r,
    outwardRadiusFraction=args.outward_radius_fraction,
    uncertaintyEtaCap=args.uncertainty_eta_cap,
)
s.addAlgorithm(mlHitSearch)

# ===== 8. Kalman Filter Track Fitting =====
# Fits the ML prototracks using seed-estimated parameters as initial values.
# Propagates through the magnetic field, updating at each measurement surface.
kalmanOptions = {
    "multipleScattering": True,
    "energyLoss": True,
    "reverseFilteringMomThreshold": 0 * u.GeV,
    "reverseFilteringCovarianceScaling": 100.0,
    "freeToBoundCorrection": acts.examples.FreeToBoundCorrection(False),
    "level": acts.logging.INFO,
    "chi2Cut": float("inf"),
}

kfAlg = acts.examples.TrackFittingAlgorithm(
    level=acts.logging.INFO,
    inputMeasurements="measurements",
    inputProtoTracks="prototracks_ml",
    inputInitialTrackParameters="estimatedparameters_ml",
    inputClusters="",
    outputTracks="kf_tracks",
    pickTrack=-1,
    fit=acts.examples.makeKalmanFitterFunction(
        trackingGeometry, field, **kalmanOptions
    ),
    calibrator=acts.examples.makePassThroughCalibrator(),
)
s.addAlgorithm(kfAlg)

# ===== 9. Track-truth matching =====
from acts.examples import TrackTruthMatcher

truthMatcher = TrackTruthMatcher(
    level=acts.logging.INFO,
    inputTracks="kf_tracks",
    inputParticles="particles_selected",
    inputMeasurementParticlesMap="measurement_particles_map",
    outputTrackParticleMatching="kf_track_particle_matching",
    outputParticleTrackMatching="kf_particle_track_matching",
)
s.addAlgorithm(truthMatcher)

# ===== 10. Performance writers =====
import acts.examples.root

# Track finding performance: efficiency, fake rate, duplication rate
s.addWriter(
    acts.examples.root.RootTrackFinderPerformanceWriter(
        level=acts.logging.INFO,
        inputTracks="kf_tracks",
        inputParticles="particles_selected",
        inputTrackParticleMatching="kf_track_particle_matching",
        inputParticleTrackMatching="kf_particle_track_matching",
        inputParticleMeasurementsMap="particle_measurements_map",
        filePath=str(outputDir / "performance_ml_kf_finding.root"),
    )
)

# Track fitting performance: parameter residuals, pulls, resolution
s.addWriter(
    acts.examples.root.RootTrackFitterPerformanceWriter(
        level=acts.logging.INFO,
        inputTracks="kf_tracks",
        inputParticles="particles_selected",
        inputTrackParticleMatching="kf_track_particle_matching",
        filePath=str(outputDir / "performance_ml_kf_fitting.root"),
    )
)

# ===== Run =====
import os
ret = s.run()
# Force-exit to avoid ONNX Runtime thread pool cleanup crash (known issue)
os._exit(0 if ret is None else int(ret))
