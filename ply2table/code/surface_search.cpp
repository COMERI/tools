/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "surface_search.h"

#include <iostream>
#include <cmath>
#include <limits>
#include <algorithm>

double getAxis(const Vertex& v, CoordinateAxis axis)
{
    switch(axis)
    {
    case CoordinateAxis::X:
        return v.x;

    case CoordinateAxis::Y:
        return v.y;

    case CoordinateAxis::Z:
        return v.z;
    }

    return 0.0;
}

SurfaceSearch::SurfaceSearch(const PlyReader& mesh,
                             const SurfaceMapping& mapping)
  :
  vertices_(mesh.vertices()),
  faces_(mesh.faces()),
  mapping_(mapping)
{
}

SurfaceSearch::SurfaceSearch(const std::vector<Vertex>& vertices,
                             const std::vector<Face>& faces,
                             const SurfaceMapping& mapping)
  :
  vertices_(vertices),
  faces_(faces),
  mapping_(mapping)
{
}

double SurfaceSearch::elevation(
    double x,
    double y,
    SearchMethod method) const
{
  switch (method) {
  case SearchMethod::NearestNode:
    return nearestNodeElevation(x, y);
    
  case SearchMethod::FaceInterpolation:
    return faceInterpolationElevation(x, y);
    
  default:
    return nearestNodeElevation(x, y);
  }
}

double SurfaceSearch::nearestNodeElevation(double x, double y) const
{
  double minDistance = std::numeric_limits<double>::max();
  
  double elevation = 0.0;
  
  for (const auto& v : vertices_) {
    // Surface coordinates:
    // horizontal 1 -> PLY x
    // horizontal 2 -> PLY z
    // elevation   -> PLY y
    
    double dx = v.x - x;
    double dy = v.z - y;
    
    double distance = dx * dx + dy * dy;
    
    
    if (distance < minDistance)
      {
        minDistance = distance;
        
        elevation = v.y;
      }
  }
  
  return elevation;
}


double SurfaceSearch::faceInterpolationElevation(
    double x,
    double y) const
{
  // Project the 3D PLY surface triangle onto the CFD search plane.
  // Current convention:
  //     PLY x -> CFD x
  //     PLY z -> CFD y
  //     PLY y -> elevation

  std::vector<double> bestValue;
  
  // ---------------------------------
  // Find the bin containing this point
  // ---------------------------------
  
  double fx = (x - binXmin_) / binDx_;
  double fy = (y - binYmin_) / binDy_;

  if (fx < 0.0 || fy < 0.0 ||
      fx >= static_cast<double>(nBinsX_) ||
      fy >= static_cast<double>(nBinsY_))
    {
      std::cout << "Point outside bins: "
                << x << " "
                << y << std::endl;
      
      return 0.0;
    }
  
  size_t iBin = static_cast<size_t>(fx);
  size_t jBin = static_cast<size_t>(fy);
  
  size_t binIndex = jBin * nBinsX_ + iBin;
  
  
  // ---------------------------------
  // Search only faces in this bin
  // ---------------------------------
  
  for (size_t i : bins_[binIndex].faces)
    {
      const Face& face = faces_[i];
      
      const Vertex& a = vertices_[face.v0];
      const Vertex& b = vertices_[face.v1];
      const Vertex& c = vertices_[face.v2];
      
      
      double ax = getAxis(a, mapping_.searchX);
      double ay = getAxis(a, mapping_.searchY);
      double az = getAxis(a, mapping_.elevation);
      
      double bx = getAxis(b, mapping_.searchX);
      double by = getAxis(b, mapping_.searchY);
      double bz = getAxis(b, mapping_.elevation);
      
      double cx = getAxis(c, mapping_.searchX);
      double cy = getAxis(c, mapping_.searchY);
      double cz = getAxis(c, mapping_.elevation);
      
      
      double denominator =
        (by - cy) * (ax - cx) +
        (cx - bx) * (ay - cy);
      
      
      if (std::abs(denominator) < 1.0e-12)
        {
          continue;
        }
      
      
      double lambda1 =
        ((by - cy) * (x - cx) +
         (cx - bx) * (y - cy)) /
        denominator;
      
      
      double lambda2 =
        ((cy - ay) * (x - cx) +
         (ax - cx) * (y - cy)) /
        denominator;
      
      
      double lambda3 = 1.0 - lambda1 - lambda2;
      
      
      if (lambda1 >= 0.0 &&
          lambda2 >= 0.0 &&
          lambda3 >= 0.0)
        {
          double zCandidate =
            lambda1 * az +
            lambda2 * bz +
            lambda3 * cz;
          
          bestValue.push_back(zCandidate);
        }
    }
  
  
  double zBest = 0.0;
  
  if (bestValue.size() < 1)
    {
      std::cout << "Error in triangle; none found!"
                << std::endl;
      
      std::cout << " Problem Point: "
                << x << " "
                << y << "\n";
    }
  else
    {
      zBest = bestValue.back();
      
      if (bestValue.size() > 1)
        {
          std::cout
            << "Multiple triangles found; will use the last one"
            << std::endl;
        }
    }
  
  return zBest;
}

std::vector<Face>
SurfaceSearch::extractFacesInRegion(double xmin,
                                    double xmax,
                                    double ymin,
                                    double ymax,
                                    double margin) const
{
  // expand a bit
  double dx = xmax - xmin;
  double dy = ymax - ymin;
  
  xmin -= margin * dx;
  xmax += margin * dx;
  
  ymin -= margin * dy;
  ymax += margin * dy;
  
  std::vector<Face> retainedFaces;
  
  for (const Face& face : faces_) {
    const Vertex& a = vertices_[face.v0];
    const Vertex& b = vertices_[face.v1];
    const Vertex& c = vertices_[face.v2];
    
    double ax = getAxis(a, mapping_.searchX);
    double ay = getAxis(a, mapping_.searchY);
    
    double bx = getAxis(b, mapping_.searchX);
    double by = getAxis(b, mapping_.searchY);
    
    double cx = getAxis(c, mapping_.searchX);
    double cy = getAxis(c, mapping_.searchY);
    
    double faceXmin = std::min({ax, bx, cx});
    double faceXmax = std::max({ax, bx, cx});
    
    double faceYmin = std::min({ay, by, cy});
    double faceYmax = std::max({ay, by, cy});
    
    if (faceXmax >= xmin &&
	faceXmin <= xmax &&
	faceYmax >= ymin &&
	faceYmin <= ymax)
      {
	retainedFaces.push_back(face);
      }
  }
  
  return retainedFaces;
}

void SurfaceSearch::buildBins(size_t nBinsX, size_t nBinsY)
{

  nBinsX_ = nBinsX;
  nBinsY_ = nBinsY;
  
  bins_.resize(nBinsX_ * nBinsY_);

  double xmin = std::numeric_limits<double>::max();
  double xmax = std::numeric_limits<double>::lowest();
  double ymin = std::numeric_limits<double>::max();
  double ymax = std::numeric_limits<double>::lowest();
  
  for (const auto& v : vertices_) {

    double sx = getAxis(v, mapping_.searchX);
    double sy = getAxis(v, mapping_.searchY);
    
    xmin = std::min(xmin, sx);
    xmax = std::max(xmax, sx);
    
    ymin = std::min(ymin, sy);
    ymax = std::max(ymax, sy);
  }
  
  binXmin_ = xmin;
  binXmax_ = xmax;
  binYmin_ = ymin;
  binYmax_ = ymax;
  
  binDx_ = (binXmax_ - binXmin_) /
    static_cast<double>(nBinsX_);
  
  binDy_ = (binYmax_ - binYmin_) /
    static_cast<double>(nBinsY_);
  
  std::cout << "Bin bounds:\n";
  std::cout << "X: " << binXmin_ << "  " << binXmax_ << "\n";
  std::cout << "Y: " << binYmin_ << "  " << binYmax_ << "\n";
  std::cout << "Bin spacing:\n";
  std::cout << "dx: " << binDx_ << "  dy: " << binDy_ << "\n";  
  
  for (size_t k = 0; k < faces_.size(); ++k) {
    
    const auto& f = faces_[k];
    
    const auto& a = vertices_[f.v0];
    const auto& b = vertices_[f.v1];
    const auto& c = vertices_[f.v2];
    
    double xmin = std::min({a.x, b.x, c.x});
    double xmax = std::max({a.x, b.x, c.x});
    
    double ymin = std::min({a.z, b.z, c.z});
    double ymax = std::max({a.z, b.z, c.z});
    
    size_t i0 = static_cast<size_t>((xmin - binXmin_) / binDx_);
    size_t i1 = static_cast<size_t>((xmax - binXmin_) / binDx_);
    
    size_t j0 = static_cast<size_t>((ymin - binYmin_) / binDy_);
    size_t j1 = static_cast<size_t>((ymax - binYmin_) / binDy_);
    
    i0 = std::min(i0, nBinsX_ - 1);
    i1 = std::min(i1, nBinsX_ - 1);
    
    j0 = std::min(j0, nBinsY_ - 1);
    j1 = std::min(j1, nBinsY_ - 1);
    
    for (size_t j = j0; j <= j1; ++j)
      {
        for (size_t i = i0; i <= i1; ++i)
          {
            size_t bin = j * nBinsX_ + i;
            bins_[bin].faces.push_back(k);
          }
      }
  }
  
  
  // -------------------------------
  // bin statistics
  // -------------------------------
  
  size_t totalAssigned = 0;
  size_t maxFaces = 0;
  
  for (const auto& bin : bins_) {
    totalAssigned += bin.faces.size();
    maxFaces = std::max(maxFaces, bin.faces.size());
  }
  
  double averageFaces =
    static_cast<double>(totalAssigned) /
    static_cast<double>(bins_.size());
  
  std::cout << "Binning summary:\n";
  std::cout << "Number of bins: " << bins_.size() << "\n";
  std::cout << "Total face assignments: " << totalAssigned << "\n";
  std::cout << "Average faces per bin: " << averageFaces << "\n";
  std::cout << "Maximum faces in one bin: " << maxFaces << "\n";

  std::cout << "buildBins this: " << this << std::endl;


  std::cout << "Stored bin bounds after build:\n";
  std::cout << binXmin_ << " "
            << binXmax_ << "\n";
  std::cout << binYmin_ << " "
            << binYmax_ << "\n";
  
  std::cout << "buildBins complete\n";
}
