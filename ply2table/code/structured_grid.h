/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef STRUCTURED_GRID_H
#define STRUCTURED_GRID_H

#include <vector>
#include "surface_search.h"

class SurfaceSearch;

struct GridPoint
{
    double x;
    double y;
    double z;
};


class StructuredGrid
{
public:

  StructuredGrid(double xmin,
		 double xmax,
		 double ymin,
		 double ymax,
		 size_t nx,
		 size_t ny);
  
  
  void create(double value);
  
  void elevation(const SurfaceSearch& search,
		 SearchMethod method);
  
  const std::vector<GridPoint>& points() const;
  
  void printSummary() const;

private:
  
  double xmin_;
  double xmax_;
  
  double ymin_;
  double ymax_;
  
  size_t nx_;
  size_t ny_;
  
  std::vector<GridPoint> points_;
};


#endif
