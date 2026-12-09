.. _complete_workflows_chapter:

Complete workflows
==================

A workflow is a list of calls to workflow jobs, with additional arguments. The
job name should be the first element on each line. Based on the two
imagined jobs, WF_1 and WF_2, we can create a small workflow example:

::

	WF_1    FGPT            FOPT
	WF_2   <RUNPATH_FILE>   <QC_PATH>/<ERTCASE>/wwct_hist   WWCT:OP_1  WWCT:OP_2

In this case we use two built-in magic strings, see documentation of :ref:`RUNPATH_FILE <ms_runpath_file>` and
:ref:`ERTCASE <ms_ertcase>`.

:code:`DEFINE` usage in workflows
---------------------------------

Variables within workflows can be defined using the :code:`DEFINE` keyword. If a :code:`DEFINE` is already set in the ert config,
and then re-specified within a workflow, the define within the workflow will overshadow
the :code:`DEFINE` from the ERT config. A :code:`DEFINE` within
the workflow will set the value of that variable **only within the scope of the workflow**, but not alter its
value outside of the workflow.


Loading workflows
-----------------

Workflows are loaded with the configuration option :code:`LOAD_WORKFLOW`:

::

	LOAD_WORKFLOW  /path/to/workflow/WFLOW1
	LOAD_WORKFLOW  /path/to/workflow/workflow2  WFLOW2

The :code:`LOAD_WORKFLOW` takes the path to a workflow file as the first
argument. By default the workflow will be labeled with the filename
internally in ERT, but you can optionally supply a second extra argument
which will be used as the name for the workflow.  Alternatively,
you can load a workflow interactively.

Loaded workflow can be executed manually (select *Run workflow* in the
experiment type dropdown and press start) or hooked in for automatic run.

.. _automatically-run-workflows:

Automatically run workflows
---------------------------------------------------

With the keyword :code:`HOOK_WORKFLOW` you can configure workflow
'hooks'; meaning workflows which will be run automatically at certain
points during ERTs execution. Currently you can hook into a workflow at these points:

- Before the experiment starts using :code:`PRE_EXPERIMENT`
- before the simulations (all forward models for a realization) start using :code:`PRE_SIMULATION`,
- after all the simulations have completed using :code:`POST_SIMULATION`,
- before the update step using :code:`PRE_UPDATE`
- after the update step using :code:`POST_UPDATE` and
- only before the first update using :code:`PRE_FIRST_UPDATE`.
- after the experiment has completed using :code:`POST_EXPERIMENT`

For non-iterative algorithms, :code:`PRE_FIRST_UPDATE` is equal to :code:`PRE_UPDATE`.
The :code:`POST_SIMULATION` hook is typically used to trigger QC workflows.

::

   HOOK_WORKFLOW preExperimentWFLOW        PRE_EXPERIMENT
   HOOK_WORKFLOW initWFLOW                 PRE_SIMULATION
   HOOK_WORKFLOW preUpdateWFLOW            PRE_UPDATE
   HOOK_WORKFLOW postUpdateWFLOW           POST_UPDATE
   HOOK_WORKFLOW QC_WFLOW1                 POST_SIMULATION
   HOOK_WORKFLOW QC_WFLOW2                 POST_SIMULATION
   HOOK_WORKFLOW postExperimentWFLOW       POST_EXPERIMENT

In this example the workflow, :code:`preExperimentWFLOW` will run,
then :code:`initWFLOW` will run at the start of every iteration, when
simulation directories have been created, just before the forward
model is submitted to the queue. The workflow :code:`preUpdateWFLOW`
will be run before the update step and :code:`postUpdateWFLOW` will be
run after the update step. At the end of each forward model run, the
two workflows :code:`QC_WFLOW1` and :code:`QC_WFLOW2` will be run.
After all iterations are complete, the :code:`postExperimentWFLOW` will
run.

Observe that the workflows being 'hooked in' with the
:code:`HOOK_WORKFLOW` must be loaded with the :code:`LOAD_WORKFLOW`
keyword.

Workflows hooked to the same point run in the order they are declared in the
config file. This also holds when :code:`HOOK_WORKFLOW` and
:code:`HOOK_WORKFLOW_JOB` are mixed, so a workflow that depends on the output
of another one only needs to be declared after it::

   HOOK_WORKFLOW_JOB first_workflow MY_JOB PRE_SIMULATION
   LOAD_WORKFLOW second_workflow
   HOOK_WORKFLOW second_workflow PRE_SIMULATION

Here :code:`first_workflow` runs before :code:`second_workflow`.

Workflow output
---------------

Output from workflow jobs is written to the ERT log.
Every job invocation gets an output that the job wrote to stdout and stderr::

    2026-07-30 10:19:33,041 - ert.workflow_runner - MainThread - INFO - Workflow job starting; hook=PRE_SIMULATION workflow=my_workflow job=MY_JOB#0
    2026-07-30 10:19:33,052 - ert.workflow_runner - MainThread - INFO - Workflow job result; hook=PRE_SIMULATION workflow=my_workflow job=MY_JOB#0 status=success
    --- arguments ---
    first_argument second_argument
    --- stdout ---
    Hello from the workflow

This covers every way a workflow can be started: hooked in with
:code:`HOOK_WORKFLOW`, run with :code:`ert workflow`, or started from the *Run
workflow* tool in the GUI. Workflows that were not started from a hook, such as
a manual run, are logged with :code:`hook=None`.

The :code:`status` field is one of :code:`success`, :code:`failed` or
:code:`cancelled`. Only :code:`failed` is logged at :code:`ERROR` level;
jobs that were stopped because the workflow was cancelled are logged at
:code:`INFO` level.

When an internal workflow job raises an exception, only the exception type and
message are added to its stderr, for example
:code:`ValueError: No RFT observations found in experiment`. The full traceback
is written to the ERT log only, and not to the terminal. Each failed workflow
job is reported with its error on the terminal, both for hooked workflows
during :code:`ert <mode>` and for :code:`ert workflow`::

    Workflow job EXPORT_RFT failed: ValueError: No RFT observations found in experiment

If the error message spans several lines, the following lines are indented
below the first. With :code:`--disable-monitoring`, these lines are not shown.

A failed job configured with :code:`STOP_ON_FAIL` stops the experiment or
:code:`ert workflow`, and its error is reported once, as the reason ERT
stopped. :code:`ert workflow` then exits with a non-zero exit code.

The *Run workflow* experiment type and plugins in the GUI show the same error in their
result dialog.

While an experiment is running, the same information is also shown live
in the *Workflows* tab of the run dialog, without having to read the ERT
log. Select an iteration from the dropdown to see the workflow jobs that
are associated with it.

Workflows hooked in with :code:`HOOK_WORKFLOW` are in addition recorded
alongside the experiment they belong to, in
:code:`<ENSPATH>/experiments/<experiment_id>/workflow_events.jsonl`. That file
holds one JSON object per job invocation and is not meant to be read directly.
Output from hooks that ran before the experiment is created, such as
:code:`PRE_EXPERIMENT`, is held back and written once the experiment exists.

To see the output of an earlier run, open *Manage experiments*, select the
experiment and open its *Workflows* tab. It lists every workflow job that has
been run for that experiment, and selecting a job shows its output.

.. _runpath-file-workflows:

Locating the realisations: <RUNPATH_FILE>
-----------------------------------------

Context must be passed between the main ERT process and the script
through the use of string substitution, in particular the 'magic' key
<RUNPATH_FILE> has been introduced for this purpose.

Many of the external workflow jobs involve looping over all the
realisations in a construction like this:

::

	for each realisation:
	    // Do something for realisation
	summarize()

When running an external job in a workflow there is no direct transfer
of information between the main ERT process and the external
script. We therefore must have a convention for transferring the
information of which realisations we have simulated on, and where they
are located in the filesystem. This is done through a file which looks
like this:

::

	0   /path/to/real0  CASE_0000
	1   /path/to/real1  CASE_0001
	...
	9   /path/to/real9  CASE_0009

The name and location of this file is available as the magical string
<RUNPATH_FILE> which is typically used as the first argument to
external workflow jobs which should iterate over all realisations.
The realisations referred to in the <RUNPATH_FILE> should be the last simulations you have run.
The file is updated every time you run simulations.
This implies that it is (currently) not so convenient to
alter which directories should be used when running a workflow.
