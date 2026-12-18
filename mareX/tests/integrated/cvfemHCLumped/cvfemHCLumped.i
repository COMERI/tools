Simulation:
  name: Transient-Heat-Conduction

linear_solvers:

  - name: solve_scalar
    type: tpetra
    method: gmres
    preconditioner: jacobi 
    tolerance: 1e-5
    max_iterations: 50
    kspace: 50
    output_level: 0

realms:

  - name: realm_1
    mesh: mesh/3d_tet4_taylor_green_0p4.exo
    use_edges: no

    equation_systems:
      name: theEqSys
      max_iterations: 1 
  
      solver_system_specification:
        temperature: solve_scalar
   
      systems:
        - HeatConduction:
            name: myHC
            max_iterations: 1
            convergence_tolerance: 1e-5

    initial_conditions:
      - constant: ic_1
        target_name: block_1
        value:
         temperature: 300.0

    material_properties:
      target_name: block_1
      specifications:
        - name: density
          type: constant
          value: 1.0
        - name: thermal_conductivity
          type: constant
          value: 1.0
        - name: specific_heat
          type: constant
          value: 2.0

    solution_options:
      name: myOptions

      options:
 
      - pde_contributions:
          temperature: [lumped_time, diffusion]

    boundary_conditions:

    - wall_boundary_condition: penalty
      target_name: surface_2
      wall_user_data:
        temperature: 600.0
    
    - wall_boundary_condition: heat_flux
      target_name: surface_1
      wall_user_data:
        heat_transfer_coefficient: 5.0
        reference_temperature: 300.0

    output:
      output_data_base_name: cvfemHCLumped.e
      output_frequency: 5
      output_node_set: no 
      output_variables:
       - temperature
       - density
       - specific_heat
       - thermal_conductivity

Time_Integrators:
  - StandardTimeIntegrator:
      name: ti_1
      start_time: 0
      termination_step_count: 200
      time_step: 1.0
      time_stepping_type: fixed
      time_step_count: 0
      second_order_accuracy: no

      realms:
        - realm_1
