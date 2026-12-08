from __future__ import annotations

import time
from typing import Callable, Optional

import ispyb.sqlalchemy
import sqlalchemy.orm
from workflows.recipe import wrap_subscribe

from cryoemservices.services.common_service import CommonService
from cryoemservices.util import ispyb_commands
from cryoemservices.util.config import config_from_file
from cryoemservices.util.models import MockRW


class EMISPyB(CommonService):
    """A service that receives information to be written to ISPyB."""

    # Logger name
    _logger_name = "cryoemservices.services.ispyb_connector"

    # ispyb connection details
    _database_session_maker: Optional[Callable] = None

    def initializing(self):
        """Subscribe the ISPyB connector queue. Received messages must be
        acknowledged. Prepare ISPyB database connection."""
        service_config = config_from_file(self._environment["config"])
        self._database_session_maker = sqlalchemy.orm.sessionmaker(
            bind=sqlalchemy.create_engine(
                ispyb.sqlalchemy.url(credentials=service_config.ispyb_credentials),
                connect_args={"use_pure": True},
            )
        )
        self.log.info("ISPyB service ready")
        wrap_subscribe(
            self._transport,
            self._environment["queue"] or "ispyb_connector",
            self.insert_into_ispyb,
            acknowledgement=True,
            allow_non_recipe_messages=True,
        )

    @staticmethod
    def get_command(command):
        return getattr(ispyb_commands, command, None)

    def insert_into_ispyb(self, rw, header, message):
        """Do something with ISPyB."""
        if not rw:
            # Incoming message is not a recipe message. Simple messages can be valid
            self.log.info("Received a simple message")
            if not isinstance(message, dict):
                self.log.error("Rejected invalid simple message")
                self._reject_message(header, requeue=False)
                return

            if message.get("parameters"):
                # TODO: remove this when Murfey doesn't send messages of this format
                self.log.warning("Received a deprecated message format")
                message = message["parameters"]

            # Create a wrapper-like object that can be passed to functions
            # as if a recipe wrapper was present.
            rw = MockRW(self._transport)
            rw.recipe_step = {"parameters": message}

        if not message:
            # Message must be a dictionary, but at this point it could be None or ""
            message = {}
        elif type(message) is str:
            message = {"status_message": message}

        def replace_with_environment(env_value):
            """Replace any $ keys with their value provided in the environment"""
            for key in rw.environment:
                if "${" + str(key) + "}" == env_value:
                    env_value = env_value.replace(
                        "${" + str(key) + "}", str(rw.environment[key])
                    )
                if f"${key}" == env_value:
                    env_value = env_value.replace(f"${key}", str(rw.environment[key]))
            return env_value

        def parameters(parameter):
            if "$" in parameter:
                # If given a $ dollar parameter, go ahead and replace it
                return replace_with_environment(parameter)

            # Otherwise look up the parameter value
            if message.get(parameter) is not None:
                base_value = message[parameter]
            else:
                base_value = rw.recipe_step["parameters"].get(parameter)
            if base_value and isinstance(base_value, str) and "$" in base_value:
                # Replace the found value if it has a $
                return replace_with_environment(base_value)
            # Return the value or None
            return base_value

        command = parameters("ispyb_command")
        if not command:
            self.log.error("Received message is not a valid ISPyB command")
            self._reject_message(header, transport=rw.transport)
            return
        command_function = self.get_command(command)
        if not command_function:
            self.log.error("Received unknown ISPyB command (%s)", command)
            self._reject_message(header, transport=rw.transport)
            return

        # Set an expiry time for this message, for delays on database synchronisation
        if not message.get("expiry_time") or header.get("dlq-reinjected"):
            message["expiry_time"] = time.time() + 600

        self.log.info("Running ISPyB call %s", command)
        try:
            with self._database_session_maker() as session:
                result = command_function(
                    message=message,
                    parameters=parameters,
                    session=session,
                )
        except Exception as e:
            self.log.error(
                f"Uncaught exception {e!r} in ISPyB function {command!r}, "
                "quarantining message and shutting down instance.",
                exc_info=True,
            )
            self._reject_message(header, transport=rw.transport)
            return

        # Store results if they are requested in the parameters or in the command
        if result:
            store_result_global = parameters("store_result")
            store_result_local = result.get("store_result")
            if store_result_local:
                rw.environment[store_result_local] = result["return_value"]
                self.log.info(
                    f"Storing {result['return_value']} in {store_result_local}"
                )
            if store_result_global:
                rw.environment[store_result_global] = result["return_value"]
                self.log.info(
                    f"Storing {result['return_value']} in {store_result_global}"
                )

        if result and result.get("success"):
            rw.set_default_channel("output")
            rw.send({"result": result.get("return_value")})
            rw.transport.ack(header)
        elif result and result.get("checkpoint"):
            rw.checkpoint(result.get("checkpoint_dict"))
            rw.transport.ack(header)
        elif message["expiry_time"] > time.time():
            self.log.warning(f"Failed call {command} due to timeout")
            self._reject_message(header, transport=rw.transport, requeue=False)
        else:
            self.log.error(f"ISPyB request for {command} failed")
            self._reject_message(header, transport=rw.transport)
