/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include <fstream>
#include <iomanip>
#include <iostream>
#include <chrono>

#include "structured_grid.h"
#include "ply_reader.h"
#include "surface_search.h"


int main()
{
  // ---------------------------------
  // define transfer type
  // ---------------------------------
  
  //SearchMethod userSearchMethod = SearchMethod::NearestNode;
  SearchMethod userSearchMethod = SearchMethod::FaceInterpolation;
  
  // ---------------------------------
  // do we use the entire PLT domain or not?
  // ---------------------------------
  const bool useCoarseSearch = true;

  // provide output
  if ( userSearchMethod == SearchMethod::NearestNode )
    std::cout << "SearchMethod::NearestNode active" << std::endl;
  else
    std::cout << "SearchMethod::FaceInterpolation active" << std::endl;
 
  if ( useCoarseSearch && userSearchMethod == SearchMethod::NearestNode )
    std::cout << "Coarse search only reduces faces (no speed up for NearestNode)" << std::endl;

  if ( useCoarseSearch )
    std::cout << "coarse search is active (no speed up for NearestNode)" << std::endl;
  else
    std::cout << "coarse search is NOT active" << std::endl;
    
  // ------------------------------------------------------------
  // define the mapping (ply to CFD)
  // ------------------------------------------------------------

  SurfaceMapping mapping;
  mapping.searchX = CoordinateAxis::X;
  mapping.searchY = CoordinateAxis::Z;
  mapping.elevation = CoordinateAxis::Y;

  // define intended output
  const bool tableForPLT = false;
  
  // ---------------------------------
  // define structured grid of interest
  // ---------------------------------

  // full nest
  const double xmin = -1.25;
  const double xmax =  1.25;
  const double ymin = -1.25;
  const double ymax =  1.25;
  const double margin = 0.10;
  
  /* core nest
     const double xmin = -0.50;
     const double xmax =  0.50;
     const double ymin = -0.50;
     const double ymax =  0.50;
     const double margin = 0.10;
  */
  
  const size_t nx = 501;
  const size_t ny = 501;

  // Dx = 1.0
  //const size_t nx = 251;
  //const size_t ny = 251;
  
  std::cout << "Dx is: " << 100.0*(xmax - xmin)/(nx-1.0) << std::endl;

  // ---------------------------------
  // define scaling/translation of the raw plt to the intended CFD mesh
  // ---------------------------------
  const double scaleFactor = 100.0; // 100 is m meter in ply to cm in CFD
  const double scaleFactorZ = 1.0;
  const double originX = -40.0;
  const double originY = 0.0;
  
  const double tanhTrans = 1.1;
  const double tanhWidth = 0.2;

  // define a central origin of the PLY file (in this case, 0,0) and then a rotation angle
  bool rotatePLY = false;
  double rotationAngleDegree = 45;
  double plyOriginX = 0.0;
  double plyOriginY = 0.0;
  double plyOriginZ = 0.0;
  
  // ---------------------------------
  // Read binary PLY surface mesh
  // ---------------------------------
  std::vector<std::string> fileNameVec;
  //fileNameVec.push_back("20160615_K1_3D_3d_scaled_reduced.ply");
  //fileNameVec.push_back("20160615_K2_3D_3d_scaled_reduced.ply");
  //fileNameVec.push_back("20160615_K11_3D_3d_scaled_reduced.ply");
  //fileNameVec.push_back("20160615_K12_3D_3d_scaled_reduced.ply");
  //fileNameVec.push_back("20160615_K13_3D_3d_scaled_reduced.ply");
  fileNameVec.push_back("ply/20160615_K14_3D_3d_scaled_reduced.ply");
  
  for ( size_t k = 0; k < fileNameVec.size(); ++k ) {

    std::string filename =  fileNameVec[k];

    // ---------------------------------
    // proceed reading the file
    // ---------------------------------
    PlyReader reader;
    
    if (!reader.readBinaryPLY(filename)) {
      return 1;
    }

    // ---------------------------------
    // Rotate imported PLY (optional)
    // ---------------------------------
    if (rotatePLY) {
      reader.rotateAboutY(rotationAngleDegree,
                          plyOriginX,
                          plyOriginY,
                          plyOriginZ);
    }
    
    // ---------------------------------
    // create structured mesh
    // ---------------------------------
    StructuredGrid grid(xmin, xmax, ymin, ymax, nx, ny);
    
    // ---------------------------------
    // Create surface search object
    // ---------------------------------
    SurfaceSearch search(reader, mapping);
     
    // ---------------------------------
    // Fill grid elevations
    // ---------------------------------

    auto start = std::chrono::high_resolution_clock::now();
    
    if ( !useCoarseSearch ) {
      grid.elevation(search, userSearchMethod);
    }
    else {
      std::vector<Face> coarseFaces =
	search.extractFacesInRegion(xmin,
				    xmax,
				    ymin,
				    ymax,
				    margin);
      
      std::cout << "Original faces : "
		<< reader.faces().size()
		<< std::endl;
      
      std::cout << "Retained faces : "
		<< coarseFaces.size()
		<< std::endl;
      
      SurfaceSearch coarseSearch(reader.vertices(),
				 coarseFaces,
				 mapping);
      
      coarseSearch.buildBins(200, 200);
      
      grid.elevation(coarseSearch, userSearchMethod);

      // provide debug output...
      
      double zN = search.nearestNodeElevation(0.0, 0.0);
      std::cout << "\nNearest Node Elevation at (0,0): "
                << zN*scaleFactor
                << "\n";
      
      double zF = coarseSearch.faceInterpolationElevation(0.0, 0.0);    
      std::cout << "\nInterplation Elevation at (0,0): "
                << zF*scaleFactor
                << "\n";
    } 
    
    auto end = std::chrono::high_resolution_clock::now();
    
    std::chrono::duration<double> elapsed = end - start;
    
    std::cout << "Full search time: "
	      << elapsed.count()
	      << " seconds\n";
 
    // ---------------------------------
    // summarize
    // ---------------------------------
    std::cout << "Summary (min/max over full domain) for file name: " << filename << std::endl;
    grid.printSummary();

    // ---------------------------------
    // what is the average surrounding elevation?
    // ---------------------------------
    double averageSurroundingNest = 0.0;
    reader.printSummary(tanhTrans, tanhWidth, averageSurroundingNest);
    
    // check some things like min/max and possible average surrounding height for structure
    double minZ = 1.0e6;
    double maxZ = -1.0e6;
    
    for (const auto& p : grid.points()) {
      const double ptX = p.x;
      const double ptY = p.y;
      const double ptZ = p.z;
      
      // were are we in the structured mesh?
      const double r = std::sqrt(ptX*ptX + ptY*ptY);
      
      // scaling outside the mesh
      const double tanhFac = 1.0 - 0.5*(1.0+std::tanh((r-tanhTrans)/tanhWidth));
      
      // min/max
      minZ = std::min(minZ, tanhFac*scaleFactor*ptZ);
      maxZ = std::max(maxZ, tanhFac*scaleFactor*ptZ);
    }
    
    // provide output for min/max
    std::cout << "min/max over nest: " << minZ << "/" << maxZ << std::endl;
    std::cout << "average height in the transition region: " << averageSurroundingNest << std::endl;

    // ---------------------------------
    // Write structured grid
    // ---------------------------------
    std::string filenameOut = filename;
    if ( rotatePLY ) {
      const std::string rotName = std::to_string(rotationAngleDegree);
      filenameOut += "_501x501_" + rotName + ".txt";
    }
    else {
      filenameOut += "_501x501.txt";
    }
    std::ofstream out(filenameOut);
    
    if (!out) {
      std::cerr << "Error opening " << filenameOut << std::endl;
      continue;
    }
    
    // provide table
    out << std::fixed << std::setprecision(6);
    out << nx << " " << ny << std::endl;
    
    for (const auto& p : grid.points()) {
      const double ptX = p.x;
      const double ptY = p.y;
      const double ptZ = p.z;
      
      const double r = std::sqrt(ptX*ptX + ptY*ptY);
      
      const double tanhFac = 1.0 - 0.5*(1.0+std::tanh((r-tanhTrans)/tanhWidth));

      if ( tableForPLT ) {
        out << ptX << " "
            << ptY << " "
            << tanhFac*ptZ << "\n";
      }
      else {
        out << originX + scaleFactor*ptX << " "
            << originY + scaleFactor*ptY << " "
            << scaleFactorZ*tanhFac*scaleFactor*ptZ - 0.0*averageSurroundingNest*scaleFactor << "\n";
      }
    }
    
    out.close();
    
  }
  
  return 0;
}
