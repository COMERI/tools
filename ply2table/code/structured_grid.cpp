/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "structured_grid.h"

#include "surface_search.h"

#include <algorithm>
#include <cstddef>
#include <iostream>


StructuredGrid::StructuredGrid(double xmin,
                               double xmax,
                               double ymin,
                               double ymax,
                               size_t nx,
                               size_t ny)
    :
    xmin_(xmin),
    xmax_(xmax),
    ymin_(ymin),
    ymax_(ymax),
    nx_(nx),
    ny_(ny)
{
    points_.resize(static_cast<size_t>(nx_) *
                   static_cast<size_t>(ny_));
}

void StructuredGrid::create(double value)
{
  double dx = (xmax_ - xmin_) / (nx_ - 1);
  double dy = (ymax_ - ymin_) / (ny_ - 1);
  
  for (size_t i = 0; i < nx_; ++i) {
    double x = xmin_ + i * dx;
    
    for (size_t j = 0; j < ny_; ++j) {
      double y = ymin_ + j * dy;
      
      size_t index = i * ny_ + j;
      
      points_[index].x = x;
      points_[index].y = y;
      points_[index].z = value;
    }
  }
}

void StructuredGrid::elevation(const SurfaceSearch& search,
                               SearchMethod method)
{
  double dx = (xmax_ - xmin_) / (nx_ - 1);
  double dy = (ymax_ - ymin_) / (ny_ - 1);
  
  for (size_t i = 0; i < nx_; ++i) {
    double x = xmin_ + i * dx;
    
    for (size_t j = 0; j < ny_; ++j) {
      double y = ymin_ + j * dy;
      
      size_t index = i * ny_ + j;
      
      points_[index].x = x;
      points_[index].y = y;

      if (std::abs(x) < 0.01 && std::abs(y) < 0.01)
        {
          std::cout << "Near zero grid point: "
                    << x << " "
                    << y << std::endl;
        }     points_[index].z = search.elevation(x, y, method);
    }
  }
}

const std::vector<GridPoint>& StructuredGrid::points() const
{
    return points_;
}

void StructuredGrid::printSummary() const
{
    std::cout << "\nStructured Grid Summary\n";
    std::cout << "-----------------------\n";

    std::cout << "Points: "
              << points_.size()
              << "\n";

    double zmin =  1.0e30;
    double zmax = -1.0e30;

    for (const auto& p : points_) {
      zmin = std::min(zmin, p.z);
      zmax = std::max(zmax, p.z);
    }


    std::cout << "Elevation range: "
              << zmin << " "
              << zmax << "\n";


    std::cout << "\nFirst points:\n";

    size_t n = std::min<size_t>(5, points_.size());

    for (size_t i = 0; i < n; ++i)
    {
        const auto& p = points_[i];

        std::cout << p.x << " "
                  << p.y << " "
                  << p.z << "\n";
    }
}
