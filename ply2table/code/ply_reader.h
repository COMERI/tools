/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef PLY_READER_H
#define PLY_READER_H

#include <string>
#include <vector>


struct Vertex
{
  double x;
  double y;
  double z;
};


struct Face
{
    unsigned int v0;
    unsigned int v1;
    unsigned int v2;
};


class PlyReader
{
public:

  bool readBinaryPLY(const std::string& filename);
  
  void rotateAboutY(double rotationAngleDegree,
                    double originX,
                    double originY,
                    double originZ);
  
  const std::vector<Vertex>& vertices() const;
  
  const std::vector<Face>& faces() const;
  
  void printSummary(const double tanhTrans, const double tanhWidth, double &averageHeight) const;
  
  bool writeAsciiPLY(const std::string& filename,
                     size_t maxFaces) const;
  
  
private:
  
  std::vector<Vertex> vertices_;
  
  std::vector<Face> faces_;
};


#endif
