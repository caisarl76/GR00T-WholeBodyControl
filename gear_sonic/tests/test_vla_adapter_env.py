def test_ik_stack_imports():
    import pink, pinocchio, qpsolvers, zmq, msgpack, mujoco  # noqa: F401
    assert "quadprog" in qpsolvers.available_solvers
    from decoupled_wbc.control.robot_model.instantiation import instantiate_g1_robot_model
    from decoupled_wbc.control.teleop.solver.body.body_ik_solver import BodyIKSolver  # noqa: F401
    from gear_sonic.utils.teleop.xr_upperbody_bridge import UpperBodyFilter, frame_from_mapping  # noqa: F401
    robot = instantiate_g1_robot_model(waist_location="upper_body")
    assert robot.supplemental_info.hand_frame_names == {
        "left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
