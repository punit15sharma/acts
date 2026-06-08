// This file is part of the Acts project.
//
// Copyright (C) 2022 CERN for the benefit of the Acts project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include "ActsExamples/TrackFinding/HitSearchMLAlgorithm.hpp"

#include "ActsExamples/EventData/IndexSourceLink.hpp"
#include "ActsExamples/Framework/WhiteBoard.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

ActsExamples::HitSearchMLAlgorithm::HitSearchMLAlgorithm(
    ActsExamples::HitSearchMLAlgorithm::Config cfg, Acts::Logging::Level lvl)
    : ActsExamples::IAlgorithm("HitSearchMLAlgorithm", lvl),
      m_cfg(std::move(cfg)),
      m_env(ORT_LOGGING_LEVEL_WARNING, "MLSimpleHitPredictor"),
      m_hitPredictor(m_env, m_cfg.nnHitPredictor.c_str()) {
  if (m_cfg.inputSeeds.empty()) {
    throw std::invalid_argument("Missing seeds input collection");
  }
  if (m_cfg.inputSpacePoints.empty()) {
    throw std::invalid_argument("Missing space point input collections");
  }
  if (m_cfg.nnHitPredictor.empty()) {
    throw std::invalid_argument("Missing nnHitPredictor ONNX model path");
  }
  if (m_cfg.outputProtoTracks.empty()) {
    throw std::invalid_argument("Missing proto tracks output collection");
  }
  if (m_cfg.windowSize < 3) {
    throw std::invalid_argument("windowSize must be >= 3");
  }
  if (m_cfg.outwardRadiusFraction <= 0.f || m_cfg.outwardRadiusFraction > 1.f) {
    throw std::invalid_argument("outwardRadiusFraction must be in (0, 1]");
  }
  if (m_cfg.uncertaintyEtaCap <= 0.f) {
    throw std::invalid_argument("uncertaintyEtaCap must be > 0");
  }

  m_inputSeeds.initialize(m_cfg.inputSeeds);
  m_inputInitialTrackParameters.maybeInitialize(
      m_cfg.inputInitialTrackParameters);

  for (const auto& spName : m_cfg.inputSpacePoints) {
    if (spName.empty()) {
      throw std::invalid_argument("Invalid space point input collection");
    }
    auto& handle = m_inputSpacePoints.emplace_back(
        std::make_unique<ReadDataHandle<SimSpacePointContainer>>(
            this,
            "InputSpacePoints#" + std::to_string(m_inputSpacePoints.size())));
    handle->initialize(spName);
  }

  m_outputProtoTracks.initialize(m_cfg.outputProtoTracks);
  m_outputInitialTrackParameters.maybeInitialize(
      m_cfg.outputInitialTrackParameters);
}

ActsExamples::ProcessCode ActsExamples::HitSearchMLAlgorithm::execute(
    const AlgorithmContext& ctx) const {
  // --- 1. Collect all space points ---
  struct SpacePointInfo {
    const SimSpacePoint* sp;
    std::size_t globalIndex;
    float r;
  };

  std::vector<SpacePointInfo> allSP;

  std::size_t globalIdx = 0;
  for (const auto& handle : m_inputSpacePoints) {
    const auto& spContainer = (*handle)(ctx);
    for (const auto& sp : spContainer) {
      float r = static_cast<float>(std::hypot(sp.x(), sp.y()));
      allSP.push_back({&sp, globalIdx, r});
      ++globalIdx;
    }
  }

  std::sort(allSP.begin(), allSP.end(),
            [](const SpacePointInfo& a, const SpacePointInfo& b) {
              return a.r < b.r;
            });

  ACTS_DEBUG("Collected " << allSP.size() << " space points");

  // --- 2. Read seeds ---
  const auto& seeds = m_inputSeeds(ctx);

  const TrackParametersContainer* initialParams = nullptr;
  if (m_inputInitialTrackParameters.isInitialized()) {
    initialParams = &m_inputInitialTrackParameters(ctx);
    if (initialParams->size() != seeds.size()) {
      ACTS_WARNING("Initial parameters size ("
                   << initialParams->size()
                   << ") does not match seeds size (" << seeds.size()
                   << "). Parameters forwarding disabled for this event.");
      initialParams = nullptr;
    }
  }

  if (seeds.empty() || allSP.empty()) {
    ProtoTrackContainer empty;
    m_outputProtoTracks(ctx, std::move(empty));
    if (m_outputInitialTrackParameters.isInitialized()) {
      TrackParametersContainer emptyParams;
      m_outputInitialTrackParameters(ctx, std::move(emptyParams));
    }
    return ProcessCode::SUCCESS;
  }

  const float normX = m_cfg.normX;
  const float normY = m_cfg.normY;
  const float normZ = m_cfg.normZ;
  const float uncBase = m_cfg.uncertainty;
  const float maxR = m_cfg.maxR;
  const float outwardFrac = m_cfg.outwardRadiusFraction;
  const float uncEtaCap = m_cfg.uncertaintyEtaCap;
  const float wXY = m_cfg.weightXY;
  const float wZ = m_cfg.weightZ;
  const int windowInputSize = m_cfg.windowSize - 1;
  const int maxMisses = m_cfg.maxMisses;

  ProtoTrackContainer protoTracks;
  TrackParametersContainer acceptedParams;

  // --- 3. Process each seed ---
  for (std::size_t iSeed = 0; iSeed < seeds.size(); ++iSeed) {
    const auto& seed = seeds[iSeed];
    const auto& sps = seed.sp();

    struct HitInfo {
      float x, y, z, r;
      const SimSpacePoint* sp;
    };

    std::vector<HitInfo> trackHits;
    trackHits.reserve(m_cfg.windowSize + m_cfg.maxExtensions);

    for (std::size_t i = 0; i < sps.size(); ++i) {
      const auto* sp = sps[i];
      if (sp == nullptr) {
        continue;
      }
      float x = static_cast<float>(sp->x());
      float y = static_cast<float>(sp->y());
      float z = static_cast<float>(sp->z());
      float r = std::hypot(x, y);
      trackHits.push_back({x, y, z, r, sp});
    }

    if (static_cast<int>(trackHits.size()) < windowInputSize) {
      continue;
    }

    std::sort(trackHits.begin(), trackHits.end(),
              [](const HitInfo& a, const HitInfo& b) { return a.r < b.r; });

    std::set<const SimSpacePoint*> usedSP;
    for (const auto& h : trackHits) {
      usedSP.insert(h.sp);
    }

    // --- 4. Iterative ML extension with miss tolerance ---
    int consecutiveMisses = 0;
    for (int ext = 0; ext < m_cfg.maxExtensions; ++ext) {
      int nHits = static_cast<int>(trackHits.size());
      if (nHits < windowInputSize) {
        break;
      }

      std::vector<float> windowCoords;
      windowCoords.reserve(windowInputSize * 3);
      for (int i = nHits - windowInputSize; i < nHits; ++i) {
        windowCoords.push_back(trackHits[i].x / normX);
        windowCoords.push_back(trackHits[i].y / normY);
        windowCoords.push_back(trackHits[i].z / normZ);
      }

      auto predNorm = m_hitPredictor.predictNextHit(windowCoords);

      float predX = predNorm[0] * normX;
      float predY = predNorm[1] * normY;
      float predZ = predNorm[2] * normZ;
      float predR = std::hypot(predX, predY);

      float lastR = trackHits.back().r;
      if (predR <= lastR * outwardFrac) {
        break;
      }
      if (predR > maxR) {
        break;
      }

      // Eta-dependent uncertainty: widen the search window at high |eta|
      float unc = uncBase;
      if (nHits >= 2) {
        const auto& h0 = trackHits[nHits - 2];
        const auto& h1 = trackHits[nHits - 1];
        float dr = h1.r - h0.r;
        float dz = std::abs(h1.z - h0.z);
        if (dr > 1e-6f) {
          float cotTheta = dz / dr;
          unc = uncBase * (1.0f + 0.5f * cotTheta);
        }
      }
      unc = std::min(unc, uncEtaCap * uncBase);

      // Weighted distance threshold: wXY * uncXY² + wZ * uncZ²
      // Use the same unc for the r pre-filter but allow more slack in z
      float uncXYSq = unc * unc;
      float uncZSq = (unc / std::sqrt(wZ)) * (unc / std::sqrt(wZ));
      float distThreshold = wXY * uncXYSq + wZ * uncZSq;

      const SimSpacePoint* bestSP = nullptr;
      float bestDistSq = distThreshold;

      for (const auto& spInfo : allSP) {
        float rDiff = spInfo.r - predR;
        if (rDiff < -unc || rDiff > unc) {
          continue;
        }
        if (usedSP.count(spInfo.sp) > 0) {
          continue;
        }

        float dx = static_cast<float>(spInfo.sp->x()) - predX;
        float dy = static_cast<float>(spInfo.sp->y()) - predY;
        float dz = static_cast<float>(spInfo.sp->z()) - predZ;
        float distSq = wXY * (dx * dx + dy * dy) + wZ * dz * dz;
        if (distSq < bestDistSq) {
          bestDistSq = distSq;
          bestSP = spInfo.sp;
        }
      }

      if (bestSP == nullptr) {
        ++consecutiveMisses;
        if (consecutiveMisses > maxMisses) {
          break;
        }
        continue;
      }

      consecutiveMisses = 0;
      float foundX = static_cast<float>(bestSP->x());
      float foundY = static_cast<float>(bestSP->y());
      float foundZ = static_cast<float>(bestSP->z());
      float foundR = std::hypot(foundX, foundY);
      trackHits.push_back({foundX, foundY, foundZ, foundR, bestSP});
      usedSP.insert(bestSP);
    }

    // --- 5. Store track using seedToPrototrack-style access ---
    if (static_cast<int>(trackHits.size()) >= m_cfg.minHits) {
      ProtoTrack protoTrack;
      for (const auto& h : trackHits) {
        if (h.sp != nullptr) {
          for (const auto& slink : h.sp->sourceLinks()) {
            protoTrack.emplace_back(slink.get<IndexSourceLink>().index());
          }
        }
      }
      if (!protoTrack.empty()) {
        protoTracks.push_back(std::move(protoTrack));
        if (initialParams != nullptr) {
          acceptedParams.push_back((*initialParams)[iSeed]);
        }
      }
    }
  }

  ACTS_INFO("ML hit search: " << seeds.size() << " seeds -> "
                               << protoTracks.size() << " proto tracks");

  m_outputProtoTracks(ctx, std::move(protoTracks));
  if (m_outputInitialTrackParameters.isInitialized()) {
    ACTS_DEBUG("Forwarding " << acceptedParams.size()
                             << " initial track parameters");
    m_outputInitialTrackParameters(ctx, std::move(acceptedParams));
  }
  return ProcessCode::SUCCESS;
}
