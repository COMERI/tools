/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef SURFACE_SEARCH_H
#define SURFACE_SEARCH_H

#include "ply_reader.h"

struct FaceBin
{
    std::vector<size_t> faces;
};

enum class CoordinateAxis
{
    X,
    Y,
    Z
};

struct SurfaceMapping
{
    CoordinateAxis searchX;
    CoordinateAxis searchY;
    CoordinateAxis elevation;
};

enum class SearchMethod
{
    NearestNode,
    FaceInterpolation
};

class SurfaceSearch
{
public:

  // real deal
  SurfaceSearch(const PlyReader& mesh,
		const SurfaceMapping& mapping);

  // unit test
  SurfaceSearch(const std::vector<Vertex>& vertices,
              const std::vector<Face>& faces,
              const SurfaceMapping& mapping);
  
  double elevation(double x, double y,
		   SearchMethod method) const;
  
  double nearestNodeElevation(double x, double y) const;
  double faceInterpolationElevation(double x, double y) const;

  std::vector<Face> extractFacesInRegion(double xmin,
					 double xmax,
					 double ymin,
					 double ymax,
					 double margin) const;

  void buildBins(size_t nBinsX, size_t nBinsY);
  
  std::vector<FaceBin> bins_;
  
  size_t nBinsX_;
  size_t nBinsY_;
  
  double binXmin_;
  double binXmax_;
  double binYmin_;
  double binYmax_;
  double binDx_;
  double binDy_;

private:
  
  const std::vector<Vertex>& vertices_;
  const std::vector<Face>& faces_;
  SurfaceMapping mapping_;
};

#endif
