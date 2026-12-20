/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "ply_reader.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>


bool PlyReader::readBinaryPLY(const std::string& filename)
{
    std::ifstream file(filename, std::ios::binary);

    if (!file)
    {
        std::cerr << "Error: Could not open file: "
                  << filename << "\n";
        return false;
    }

    std::string line;

    size_t numVertices = 0;
    size_t numFaces = 0;


    // Read header
    while (std::getline(file, line))
    {
        if (line.find("element vertex") == 0)
        {
            std::stringstream ss(line);

            std::string word;

            ss >> word;        // element
            ss >> word;        // vertex
            ss >> numVertices;
        }

        if (line.find("element face") == 0)
        {
            std::stringstream ss(line);

            std::string word;

            ss >> word;        // element
            ss >> word;        // face
            ss >> numFaces;
        }

        if (line == "end_header")
        {
            break;
        }
    }


    if (numVertices == 0)
    {
        std::cerr << "Error: No vertices found in header.\n";
        return false;
    }


    std::cout << "Reading vertices: "
              << numVertices << "\n";

    std::cout << "Reading faces: "
              << numFaces << "\n";


    vertices_.clear();
    faces_.clear();

    vertices_.reserve(numVertices);
    faces_.reserve(numFaces);


    // -----------------------------
    // Read vertices
    // -----------------------------

    for (size_t i = 0; i < numVertices; ++i)
    {
        float x;
        float y;
        float z;

        file.read(reinterpret_cast<char*>(&x), sizeof(float));
        file.read(reinterpret_cast<char*>(&y), sizeof(float));
        file.read(reinterpret_cast<char*>(&z), sizeof(float));

        // Skip RGBA
        char color[4];
        file.read(color, 4);


        if (!file)
        {
            std::cerr << "Error reading vertex "
                      << i << "\n";
            return false;
        }


        vertices_.push_back({x, y, z});
    }


    // -----------------------------
    // Read faces
    // -----------------------------

    for (size_t i = 0; i < numFaces; ++i)
    {
        unsigned char n;

        file.read(reinterpret_cast<char*>(&n),
                  sizeof(unsigned char));


        if (n != 3)
        {
            std::cerr << "Error: Non-triangular face encountered.\n";
            return false;
        }


        int v0;
        int v1;
        int v2;

        file.read(reinterpret_cast<char*>(&v0),
                  sizeof(int));

        file.read(reinterpret_cast<char*>(&v1),
                  sizeof(int));

        file.read(reinterpret_cast<char*>(&v2),
                  sizeof(int));


        if (!file)
        {
            std::cerr << "Error reading face "
                      << i << "\n";
            return false;
        }


        faces_.push_back(
        {
            static_cast<unsigned int>(v0),
            static_cast<unsigned int>(v1),
            static_cast<unsigned int>(v2)
        });
    }


    return true;
}

void PlyReader::rotateAboutY(double rotationAngleDegree,
                             double originX,
                             double originY,
                             double originZ)
{
  const double theta = rotationAngleDegree * M_PI / 180.0;
  
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  
  for (auto& v : vertices_) {
    // Translate to rotation origin
    double x = v.x - originX;
    double y = v.y - originY;
    double z = v.z - originZ;
    
    // Rotate about Y axis
    double xr =  c * x + s * z;
    double yr =  y;
    double zr = -s * x + c * z;
    
    // Translate back
    v.x = xr + originX;
    v.y = yr + originY;
    v.z = zr + originZ;
  }
}

const std::vector<Vertex>& PlyReader::vertices() const
{
    return vertices_;
}



const std::vector<Face>& PlyReader::faces() const
{
    return faces_;
}


void PlyReader::printSummary(const double tanhTrans, const double tanhWidth, double &averageHeight) const
{
    std::cout << "\nPLY Summary\n";
    std::cout << "------------\n";

    std::cout << "Vertices: "
              << vertices_.size()
              << "\n";

    std::cout << "Faces: "
              << faces_.size()
              << "\n";


    if (vertices_.empty())
    {
        return;
    }


    double xmin =  1.0e30;
    double xmax = -1.0e30;
    double ymin =  1.0e30;
    double ymax = -1.0e30;
    double zmin =  1.0e30;
    double zmax = -1.0e30;

    double averageD = 0.0;
    double averageW = 0.0;

    for (const auto& v : vertices_) {
      
      xmin = std::min(xmin, v.x);
      xmax = std::max(xmax, v.x);
      
      ymin = std::min(ymin, v.y);
      ymax = std::max(ymax, v.y);
      
      zmin = std::min(zmin, v.z);
      zmax = std::max(zmax, v.z);

      // locate blending on average
      const double ptX = v.x;
      const double ptY = v.y;
      const double ptZ = v.z;
      const double r = std::sqrt(ptX*ptX + ptY*ptY);

      // scaling outside the mesh
      const double tanhFac = 1.0 - 0.5*(1.0+std::tanh((r-tanhTrans)/tanhWidth));

      // are we in the buffer region?
      if ( r > tanhTrans && r < (tanhTrans + tanhWidth) ) {
	averageD += tanhFac;
	averageW += tanhFac*ptZ;
      }
    }

    averageHeight = averageW/averageD;

    std::cout << std::setprecision(8);

    std::cout << "\nBounds:\n";

    std::cout << "x: "
              << xmin << " "
              << xmax << "\n";

    std::cout << "y: "
              << ymin << " "
              << ymax << "\n";

    std::cout << "z: "
              << zmin << " "
              << zmax << "\n";

    std::cout << "average height in buffer regio around the buffer region: "
              << averageHeight << "\n";

    std::cout << "\nFirst vertices:\n";

    const size_t n = std::min<size_t>(5, vertices_.size());

    for (size_t i = 0; i < n; ++i)
    {
        const auto& v = vertices_[i];

        std::cout << i << ": "
                  << v.x << " "
                  << v.y << " "
                  << v.z << "\n";
    }


    if (!faces_.empty())
    {
        const auto& f = faces_[0];

        std::cout << "\nFirst face:\n";

        std::cout << "indices: "
                  << f.v0 << " "
                  << f.v1 << " "
                  << f.v2 << "\n";


        const auto& a = vertices_[f.v0];
        const auto& b = vertices_[f.v1];
        const auto& c = vertices_[f.v2];


        std::cout << "\nFace coordinates:\n";

        std::cout << "A: "
                  << a.x << " "
                  << a.y << " "
                  << a.z << "\n";

        std::cout << "B: "
                  << b.x << " "
                  << b.y << " "
                  << b.z << "\n";

        std::cout << "C: "
                  << c.x << " "
                  << c.y << " "
                  << c.z << "\n";
    }
}



bool PlyReader::writeAsciiPLY(const std::string& filename,
                              size_t maxFaces) const
{
    std::ofstream out(filename);

    if (!out)
    {
        std::cerr << "Error: Could not open output file: "
                  << filename << "\n";
        return false;
    }


    size_t nFaces = std::min(maxFaces, faces_.size());


    std::vector<unsigned char> used(vertices_.size(), 0);

    for (size_t i = 0; i < nFaces; ++i)
    {
        used[faces_[i].v0] = 1;
        used[faces_[i].v1] = 1;
        used[faces_[i].v2] = 1;
    }


    std::vector<unsigned int> newID(vertices_.size(), 0);
    std::vector<Vertex> newVertices;


    for (size_t i = 0; i < vertices_.size(); ++i)
    {
        if (used[i])
        {
            newID[i] = static_cast<unsigned int>(newVertices.size());
            newVertices.push_back(vertices_[i]);
        }
    }


    out << "ply\n";
    out << "format ascii 1.0\n";

    out << "element vertex "
        << newVertices.size()
        << "\n";

    out << "property float x\n";
    out << "property float y\n";
    out << "property float z\n";

    out << "element face "
        << nFaces
        << "\n";

    out << "property list uchar int vertex_indices\n";
    out << "end_header\n";


    for (const auto& v : newVertices)
    {
        out << v.x << " "
            << v.y << " "
            << v.z << "\n";
    }


    for (size_t i = 0; i < nFaces; ++i)
    {
        const auto& f = faces_[i];

        out << "3 "
            << newID[f.v0] << " "
            << newID[f.v1] << " "
            << newID[f.v2] << "\n";
    }


    return true;
}
