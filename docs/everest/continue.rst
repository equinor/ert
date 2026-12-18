.. _cha_continue:

**************************
Continuing an optimization
**************************

An optimization can be continued from the output of an earlier run, for instance
to run more batches after the earlier run reached ``max_batch_num``, or after it
stopped because of an error. The new run starts the optimization from the
beginning, but it reuses the stored results of the earlier run for the batches
that request the same simulations. For these batches, the forward model is not
run again.

To continue a run, set ``continue_from`` to the output folder of the earlier
run, and choose a new output folder. For instance, if the
:ref:`cha_minimal_example` was run with a lower ``max_batch_num``, these
settings continue it up to 10 batches:

everest_config.yml::

    optimization:
      algorithm: optpp_q_newton
      convergence_tolerance: 0.005
      max_batch_num: 10

    environment:
      simulation_folder: sim_output
      output_folder: everest_optimization_continued
      continue_from: everest_optimization

Then start the run as usual::

    ~/everest_example$: everest run everest_config.yml

The earlier run is not modified.

.. important::

   The forward model output of a reused batch is not copied, moved, or linked
   to the new run. It remains only in the simulation folder of the run that
   evaluated the batch. By default, the simulation folder of a run is inside its
   output folder, so deleting the output folder of that run also deletes this
   forward model output. See :ref:`cha_continue_forward_model_output`.


Folders
-------

``continue_from`` is the ``output_folder`` of the earlier run. A relative path
is relative to the directory of the configuration file.

The ``output_folder`` and ``simulation_folder`` of the new run must not be equal
to, contain, or be inside the output and simulation folders of the earlier run.
``everest run`` stops with an error if these folders overlap or if the storage
in ``continue_from`` does not contain exactly one EVEREST experiment.

Configuration
-------------

The new configuration must match the configuration of the earlier run, except
for these settings:

* ``config_path``;
* ``environment.output_folder``, ``environment.simulation_folder``,
  ``environment.continue_from``, and ``environment.log_level``;
* ``optimization.max_batch_num``, ``optimization.max_function_evaluations``,
  and ``optimization.max_iterations``;
* any setting under ``simulator`` or ``server``.

All other settings must match. For example, ``optimization.convergence_tolerance``
must not change. EVEREST checks the configuration before creating the new
experiment or copying batches. A run without a recorded configuration, such as
one created by an older EVEREST version, cannot be continued.

If ``random_seed`` is omitted, EVEREST reuses the seed recorded for the earlier
run. If it is set, it must have the same value as that seed.


Which batches are reused
------------------------

At the start of the run, EVEREST copies the stored batches of the earlier run
into the storage of the new run, starting at the first batch and ending before
the first batch that did not complete successfully.

Copying a batch requires the same parameter configuration in both runs. This
includes the initial guesses, bounds, and perturbation settings of the controls.

When the optimizer requests a batch that has a copy, EVEREST compares the
request with the stored batch. The stored results are reused if the request has:

* the same number of simulations,
* the same model realizations,
* the same perturbations,
* the same control values.

If the request differs, EVEREST reports a warning, and evaluates this batch and
all later batches by running the forward model. The copies of these batches are
deleted from the storage of the new run. Batches after the last copied batch are
always evaluated.

Stored results are only reused while the optimizer follows the same path as in
the earlier run, requesting the same batches. Some settings do not change the
path: for instance, ``max_batch_num`` only limits the number of batches. Other
settings do change the path: for instance, ``random_seed``, which determines the
perturbed controls. For other settings,
whether the path changes depends on the setting and on the optimization
algorithm. A run with the changed configuration shows which batches are
reused, and gives a warning at the first batch that is not.

If the earlier run did not set ``random_seed``, EVEREST generated a seed for it
and records it with the experiment in storage. Omitting ``random_seed`` when
continuing reuses that value.


.. _cha_continue_forward_model_output:

Forward model output of reused batches
--------------------------------------

EVEREST does not run the forward model for a reused batch, and does not copy,
move, or link the forward model output of the batch to the new run. The
simulation folder of the new run only contains the batches that the new run
evaluated. The forward model output of a reused batch remains in the simulation
folder of the run that evaluated it. If the earlier run was itself continued
from another run, this can be the simulation folder of that run, or of a run
before it.

For instance, if the earlier run in the example above stopped after three
batches, and the new run reuses these batches, the forward model output of
batches 0 to 2 is in the simulation folder of the earlier run, and the output of
batch 3 and later batches is in the simulation folder of the new run::

    everest_optimization/sim_output/batch_0
    everest_optimization/sim_output/batch_1
    everest_optimization/sim_output/batch_2
    everest_optimization_continued/sim_output/batch_3
    everest_optimization_continued/sim_output/batch_4
    ...

The storage of the new run contains a copy of the stored results of the reused
batches, such as the control values, and the objective and constraint values.
Deleting the output folder of the earlier run does not affect this copy. The
files that the forward model wrote in the simulation folder are not part of the
stored results.

A relative ``simulation_folder`` is inside the ``output_folder``. In that case,
deleting or moving the output folder of a run also deletes or moves the forward
model output of the batches it evaluated, including the batches that later runs
reuse.

If the earlier run set ``delete_run_path`` in the ``simulator`` section, the
forward model output of its successful simulations was deleted during that run.
The ``simulator`` section may differ between the two runs, so check this
setting in the configuration of the earlier run.

A batch that is evaluated again by the new run has a folder with the same name
in both simulation folders. This happens for a batch that failed in the earlier
run, and for the batches from the first batch that is not reused. The folder in
the simulation folder of the earlier run contains the output of the earlier run,
which the new run does not use.


Output
------

The console shows ``reused`` in the header of a reused batch, for instance::

    ================== Optimization progress (Batch #0, reused) ==================

The console also shows the warning when a batch is not reused, for instance::

    Warning: Cannot reuse batch 0 because the requested control values differ from the stored batch. Evaluating this and later batches.

The log file ``everserver.log`` in the ``logs`` directory of the output folder
lists which batches were copied, reused, and deleted.


Branching from a continued run
------------------------------

The ``everest branch`` command does not accept a configuration that sets
``continue_from``. The command writes a configuration with new initial values
for the controls. To branch from a batch of a continued run, remove
``continue_from`` from its configuration file before running ``everest branch``.
