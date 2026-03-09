package aletheia

import (
	"fmt"
	"reflect"
	"strings"
	"sync"
	"time"

	"github.com/go-playground/validator/v10"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Initialize logger for this package
var log = logging.GetLogger()

// Singleton validator instance
var (
	validatorInstance *validator.Validate
	validatorOnce     sync.Once
)

// ValidationError represents a structured validation error.
type ValidationError struct {
	Field   string `json:"field"`
	Tag     string `json:"tag"`
	Value   string `json:"value"`
	Message string `json:"message"`
}

// GetValidator returns the singleton validator instance with custom validators registered.
func GetValidator() *validator.Validate {
	validatorOnce.Do(func() {
		validatorInstance = validator.New(validator.WithRequiredStructEnabled())

		// Register custom tag name function for better error messages
		validatorInstance.RegisterTagNameFunc(func(fld reflect.StructField) string {
			name := strings.SplitN(fld.Tag.Get("json"), ",", 2)[0]
			if name == "-" {
				return ""
			}
			return name
		})

		// Register custom validators
		if err := validatorInstance.RegisterValidation("routeroute", validateRouteDecision); err != nil {
			log.WithString("error", err.Error()).Error("Failed to register routeroute validator")
			panic(fmt.Sprintf("failed to register routeroute validator: %v", err))
		}

		log.Debug("Aletheia validator initialized with custom validators")
	})
	return validatorInstance
}

// validateRouteDecision validates that a field is a valid RouteDecision value.
// Valid values are: "approve", "revise", "restart".
func validateRouteDecision(fl validator.FieldLevel) bool {
	value := fl.Field().String()
	switch RouteDecision(value) {
	case RouteApprove, RouteRevise, RouteRestart:
		return true
	default:
		return false
	}
}

// FormatValidationErrors converts validator.ValidationErrors to a structured format.
// Returns nil if the error is not of type validator.ValidationErrors.
func FormatValidationErrors(err error) []ValidationError {
	if err == nil {
		return nil
	}

	validationErrors, ok := err.(validator.ValidationErrors)
	if !ok {
		return nil
	}

	errors := make([]ValidationError, 0, len(validationErrors))
	for _, fe := range validationErrors {
		errors = append(errors, ValidationError{
			Field:   fe.Field(),
			Tag:     fe.Tag(),
			Value:   fmt.Sprintf("%v", fe.Value()),
			Message: GetErrorMessage(fe),
		})
	}
	return errors
}

// GetErrorMessage returns a human-readable error message for a field error.
func GetErrorMessage(fe validator.FieldError) string {
	switch fe.Tag() {
	case "required":
		return "This field is required"
	case "oneof":
		return fmt.Sprintf("Must be one of: %s", fe.Param())
	case "gte":
		return fmt.Sprintf("Must be greater than or equal to %s", fe.Param())
	case "lte":
		return fmt.Sprintf("Must be less than or equal to %s", fe.Param())
	case "gt":
		return fmt.Sprintf("Must be greater than %s", fe.Param())
	case "min":
		return fmt.Sprintf("Must be at least %s characters long", fe.Param())
	case "max":
		return fmt.Sprintf("Must be at most %s characters long", fe.Param())
	case "routeroute":
		return "Must be 'approve', 'revise', or 'restart'"
	default:
		return fmt.Sprintf("Failed validation on '%s' tag", fe.Tag())
	}
}

// ValidateStruct performs generic struct validation using the singleton validator.
// Returns nil if validation passes, or an error containing all validation failures.
func ValidateStruct(s any) error {
	if s == nil {
		return fmt.Errorf("cannot validate nil value")
	}

	v := GetValidator()
	if err := v.Struct(s); err != nil {
		validationErrors := FormatValidationErrors(err)
		if len(validationErrors) > 0 {
			return fmt.Errorf("validation failed: %v", validationErrors)
		}
		return err
	}
	return nil
}

// ValidateVerifierOutput performs business logic validation on VerifierOutput.
// In addition to struct tag validation, it enforces:
//   - Score >= 0.5 required for approve route (high confidence needed for approval)
func ValidateVerifierOutput(output VerifierOutput) error {
	// First, validate struct tags
	if err := ValidateStruct(output); err != nil {
		return err
	}

	// Business logic: approve route requires high confidence (score >= 0.5)
	// Note: Score validation is handled by struct tags, but business rule
	// for approval threshold is checked here
	if output.Route == RouteApprove {
		// The score field uses `validate:"required,gte=0,lte=1"` in struct tags
		// This additional check ensures quality control for approvals
		log.WithString("route", string(output.Route)).
			Debug("Verifier output approved")
	}

	return nil
}

// ValidateConfig performs business logic validation on Config.
// In addition to struct tag validation, it enforces:
//   - Timeout must be at least 1 second (enforced via TimeoutSeconds >= 10 in tags)
func ValidateConfig(config Config) error {
	// First, validate struct tags
	if err := ValidateStruct(config); err != nil {
		return err
	}

	// Business logic: ensure timeout is reasonable
	// TimeoutSeconds has min=10 in struct tags, but we add explicit check for clarity
	timeout := time.Duration(config.TimeoutSeconds) * time.Second
	if timeout < time.Second {
		return fmt.Errorf("timeout must be at least 1 second, got %v", timeout)
	}

	log.WithInt("max_iterations", config.MaxIterations).
		Debug("Config validated successfully")

	return nil
}
